"""Infra-track metrics: how faithful is a rebuilt KV cache, and how much compute did it cost.

Everything here is **answer-independent**: no option letters, no task accuracy. A rebuilt cache is compared against
the exact `full` recompute of the same edited context, at three levels:
  1. cache level    -- per-layer relative error of K and V (and of the already-rotated keys at layer 0, which the
                       M-RoPE shift makes exact);
  2. state level    -- relative error of the final hidden state;
  3. behaviour level-- next-token distribution and teacher-forced NLL on a fixed probe continuation.
Cost is reported both hardware-independent (tokens, FLOPs, ViT frames) and measured (latency, peak memory).
"""
import torch
import torch.nn.functional as F

from ..kvops import cache_layers

EPS = 1e-12


# ---------------------------------------------------------------- tensor-level helpers
def rel_l2(a, b):
    """||a-b|| / ||b||, computed in fp32."""
    a, b = a.float(), b.float()
    return float((a - b).norm() / b.norm().clamp_min(EPS))


def max_abs(a, b):
    return float((a.float() - b.float()).abs().max())


def cos_sim(a, b):
    a, b = a.float().flatten(), b.float().flatten()
    return float(F.cosine_similarity(a, b, dim=0))


def ranges_to_index(ranges, device):
    idx = [torch.arange(a, b, device=device) for a, b in ranges if b > a]
    return torch.cat(idx) if idx else torch.zeros(0, dtype=torch.long, device=device)


def kv_error(ref_cache, cand_cache, ranges, layers=None):
    """Per-layer relative error of keys and values over the given token ranges of the new sequence.

    Returns {"k_rel_l2": [per layer], "v_rel_l2": [...], "k_max_abs": [...], "n_tokens": int}.
    Layer 0 keys are the direct evidence that the M-RoPE shift is correct; deeper layers quantify the approximation.
    """
    rk, rv = cache_layers(ref_cache)
    ck, cv = cache_layers(cand_cache)
    sel = ranges_to_index(ranges, rk[0].device)
    out = {"k_rel_l2": [], "v_rel_l2": [], "k_max_abs": [], "v_max_abs": [], "n_tokens": int(sel.numel())}
    if sel.numel() == 0:
        return out
    for li in (layers if layers is not None else range(len(rk))):
        a, b = rk[li][:, :, sel], ck[li][:, :, sel]
        c, d = rv[li][:, :, sel], cv[li][:, :, sel]
        out["k_rel_l2"].append(rel_l2(b, a))
        out["v_rel_l2"].append(rel_l2(d, c))
        out["k_max_abs"].append(max_abs(b, a))
        out["v_max_abs"].append(max_abs(d, c))
    return out


def dist_error(ref_logits, cand_logits, topk=5):
    """Next-token distribution error: KL(ref || cand), total variation, top-1 agreement, top-k overlap."""
    lr, lc = F.log_softmax(ref_logits.float(), -1), F.log_softmax(cand_logits.float(), -1)
    pr = lr.exp()
    tr = ref_logits.topk(topk).indices.tolist()
    tc = cand_logits.topk(topk).indices.tolist()
    return {"kl": float((pr * (lr - lc)).sum()), "tv": float(0.5 * (pr - lc.exp()).abs().sum()),
            "top1_same": tr[0] == tc[0], "topk_overlap": len(set(tr) & set(tc)) / topk,
            "rank_of_ref_top1": int((cand_logits > cand_logits[tr[0]]).sum())}


# ---------------------------------------------------------------- behaviour-level probe
# A neutral continuation prompt: it opens an assistant turn, so the text that follows is something the model actually
# wants to say. The probe target is the model's OWN greedy continuation under the exact cache, which makes the NLL
# small and stable; an approximate cache is then scored by how much less likely that same continuation becomes.
PROBE_PROMPT = ("Name the single segment that matters most for the question and say what is visible in it."
                "<|im_end|>\n<|im_start|>assistant\n")


@torch.no_grad()
def _teacher_forced(engine, state, prompt_ids, target_ids):
    """Logits predicting `target_ids` after `prompt_ids`. The cache is cropped back afterwards."""
    from ..engine import new_stats
    L0 = state.cache.get_seq_length()
    p0 = int(state.pos.max()) + 1
    ids = list(prompt_ids) + list(target_ids)
    emb = engine.lm.embed_tokens(torch.tensor(ids, device=engine.dev))
    pos = torch.arange(p0, p0 + len(ids)).view(1, -1).expand(3, -1)
    h = engine.forward_hidden(state.cache, emb, pos, new_stats())
    state.cache.crop(L0)
    return engine.logits(h[len(prompt_ids) - 1:-1])        # (T, V), aligned with target_ids


@torch.no_grad()
def probe_reference(engine, ref_state, n_tokens=32, prompt=PROBE_PROMPT):
    """The exact cache's own greedy continuation: (prompt_ids, target_ids, teacher-forced ref logits)."""
    pids = engine.tok(prompt, add_special_tokens=False).input_ids
    text = engine.generate(ref_state, prompt, max_new=n_tokens)
    tids = engine.tok(text, add_special_tokens=False).input_ids
    if not tids:                                            # model wanted to stop immediately
        return pids, [], None
    return pids, tids, _teacher_forced(engine, ref_state, pids, tids)


def nll(logits, ids):
    return float(F.cross_entropy(logits.float(), torch.tensor(ids, device=logits.device)))


def probe_error(engine, cand_state, probe):
    """How much less likely is the reference continuation under the candidate cache (plus per-position KL)."""
    pids, tids, ref_logits = probe
    if not tids:
        return {"n_tokens": 0}
    lc = _teacher_forced(engine, cand_state, pids, tids)
    a, b = F.log_softmax(ref_logits.float(), -1), F.log_softmax(lc.float(), -1)
    kl = (a.exp() * (a - b)).sum(-1)
    n_ref, n_cand = nll(ref_logits, tids), nll(lc, tids)
    return {"n_tokens": len(tids), "nll_ref": n_ref, "nll_cand": n_cand, "nll_delta": n_cand - n_ref,
            "kl_mean": float(kl.mean()), "kl_max": float(kl.max()),
            "argmax_agree": float((ref_logits.argmax(-1) == lc.argmax(-1)).float().mean())}


# ---------------------------------------------------------------- cost
def flops(stats, cfg):
    """Theoretical rebuild FLOPs. cfg: {p_llm, p_vit, layers, d_model, vit_patches_per_frame}.

    LLM: 2*P*T for the matmuls over T prefilled tokens, plus 4*L*d*A for attention, where A = sum over prefilled
    tokens of the number of key positions they attend to (`attn_ctx`). ViT: 2*P_vit*patches.
    Relocated tokens cost only the key rotation, O(T*L*kv_heads*head_dim), which is negligible and reported separately.
    """
    t = stats.get("computed_tokens", 0)
    llm = 2 * cfg["p_llm"] * t + 4 * cfg["layers"] * cfg["d_model"] * stats.get("attn_ctx", 0)
    vit = 2 * cfg["p_vit"] * stats.get("vit_frames", 0) * cfg["vit_patches_per_frame"]
    return {"flops_llm": llm, "flops_vit": vit, "flops_total": llm + vit}


def cost_of(stats, cfg):
    out = {k: stats.get(k, 0) for k in ("computed_tokens", "relocated_tokens", "reused_prefix_tokens", "vit_frames",
                                        "n_reloc", "n_reloc_candidates", "delta_fail", "attn_ctx")}
    out.update(flops(stats, cfg))
    out["latency_s"] = stats.get("latency", 0.0)
    out["vit_s"] = stats.get("vit_time", 0.0)
    out["llm_latency_s"] = out["latency_s"] - out["vit_s"]
    out["peak_mem_gb"] = stats.get("peak_mem_gb", 0.0)
    return out


def model_cfg(engine, seg):
    """Parameter counts and shapes needed by flops(), read from the live model and one representative segment."""
    m = engine.model
    vis = getattr(m, "visual", None) or m.model.visual
    body = m.model.language_model if hasattr(m.model, "language_model") else m.model
    tc = getattr(m.config, "text_config", m.config)
    h, w = engine._hw(seg) if hasattr(engine, "_hw") else (seg.h, seg.w)   # Qwen3-VL resizes segments
    ppf = (h // engine.patch) * (w // engine.patch) / engine.tps            # ViT patches per video frame
    return {"p_llm": sum(p.numel() for p in body.parameters()) + sum(p.numel() for p in m.lm_head.parameters()),
            "p_vit": sum(p.numel() for p in vis.parameters()),
            "layers": tc.num_hidden_layers, "d_model": tc.hidden_size, "vit_patches_per_frame": ppf}

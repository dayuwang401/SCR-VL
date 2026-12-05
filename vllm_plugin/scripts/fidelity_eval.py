"""Answer-free fidelity evaluation, aligned with vctx infra-eval metrics.

Measures two things without looking at the answer key:
  1. Per-layer KV error  — requires SCRVL_DUMP=1 (connector gathers session blocks to npz after
                           turn 1; a second run with the same session collects the SCR result).
  2. Probe KL            — teacher-forces the reference's greedy continuation under the SCR KV
                           cache via prompt_logprobs; no raw KV access needed.

For each question the script runs three requests:
  P1 (cold, session s): full initial context + localize → generates probe_tokens of continuation
                        (the reference target text, also saved for the KV dump baseline).
  P2 (SCR,  session s): edited context + probe_text appended → prompt_logprobs only
  P3 (ref,  no session): same as P2 but fresh prefill → prompt_logprobs only
Then KL(ref || scr) is computed per probe position: same formula as infra_eval.probe_error.

If SCRVL_DUMP=1 the connector writes <DUMP_DIR>/<sid>.npz after P1 completes.
Run a matching plain-prefill (turn 2 with no session) to produce <DUMP_DIR>/<sid>_ref.npz.
Then kv_error() reads both npz files and reports per-layer k_rel_l2 and v_rel_l2.

Usage:
    CUDA_VISIBLE_DEVICES=0 SCRVL_ALLOW_ASYNC=1 SCRVL_K=6 SCRVL_DUMP=1 \\
        $PY scripts/fidelity_eval.py --task vniah --n 10 --conc 2 \\
        --out runs/fidelity_vniah.jsonl

Output columns (per question):
    nll_delta, kl_mean, kl_max, argmax_agree — probe metrics (always)
    k0_rel_l2_mean, v0_rel_l2_mean, k_rel_l2_mean (all layers), v_rel_l2_mean — if dump present
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

VCTX = os.environ.get("VCTX_ROOT", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
SCRVL = os.environ.get("SCRVL_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, VCTX)
sys.path.insert(0, SCRVL)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

PROBE_TOKENS = 32           # how many continuation tokens to teacher-force
PROBE_LOGPROBS = 20         # vLLM max prompt_logprobs = 20


def _kl_from_lp(lp_ref: dict, lp_scr: dict) -> float:
    """KL(ref || scr) from two {tok_id: logprob} dicts. Same formula as infra_eval."""
    common = set(lp_ref) & set(lp_scr)
    if not common:
        return float("nan")
    p_ref_sum = sum(math.exp(lp_ref[t]) for t in common)
    if p_ref_sum < 1e-12:
        return float("nan")
    kl = sum(math.exp(lp_ref[t]) * (lp_ref[t] - lp_scr[t]) for t in common)
    return kl / p_ref_sum      # re-normalise the truncated ref distribution


def _probe_metrics(ref_lps: list, scr_lps: list, probe_ids: list) -> dict:
    """ref/scr_lps: list of {tok_id: logprob} dicts, one per probe position."""
    n = min(len(ref_lps), len(scr_lps), len(probe_ids))
    if n == 0:
        return {"n_tokens": 0}
    kls, argmax_agree, nll_ref_sum, nll_scr_sum = [], [], 0.0, 0.0
    for i in range(n):
        tid = probe_ids[i]
        kls.append(_kl_from_lp(ref_lps[i], scr_lps[i]))
        try:
            ref_keys = list(ref_lps[i].keys())
            scr_keys = list(scr_lps[i].keys())
            ref_top = max(ref_keys, key=ref_lps[i].get) if ref_keys else None
            scr_top = max(scr_keys, key=scr_lps[i].get) if scr_keys else None
        except (ValueError, AttributeError):
            ref_top = scr_top = None
        argmax_agree.append(ref_top == scr_top if (ref_top is not None and scr_top is not None) else False)
        nll_ref_sum += -ref_lps[i].get(tid, -20.0) if ref_lps[i] else 20.0
        nll_scr_sum += -scr_lps[i].get(tid, -20.0) if scr_lps[i] else 20.0
    kls_valid = [x for x in kls if not math.isnan(x)]
    return {
        "n_tokens": n,
        "nll_ref": nll_ref_sum / n,
        "nll_cand": nll_scr_sum / n,
        "nll_delta": (nll_scr_sum - nll_ref_sum) / n,
        "kl_mean": sum(kls_valid) / len(kls_valid) if kls_valid else float("nan"),
        "kl_max": max(kls_valid) if kls_valid else float("nan"),
        "argmax_agree": sum(argmax_agree) / n,
    }


def _kv_error(ref_path: str, scr_path: str) -> dict | None:
    """Per-layer relative L2 error of K and V between two dump npz files."""
    try:
        import numpy as np
        ref = np.load(ref_path)
        scr = np.load(scr_path)
        n = int(ref["n_tokens"])
        groups = sorted({int(k.split("_")[0][1:]) for k in ref.files if k.endswith("_k")})
        layers_per_group = max(
            sum(1 for k in ref.files if k.startswith(f"g{g}_") and k.endswith("_k"))
            for g in groups
        )
        k_errs, v_errs = [], []
        for g in groups:
            for li in range(layers_per_group):
                rk = ref[f"g{g}_l{li}_k"][:n]
                sk = scr[f"g{g}_l{li}_k"][:n]
                rv = ref[f"g{g}_l{li}_v"][:n]
                sv = scr[f"g{g}_l{li}_v"][:n]
                norm_k = float(np.linalg.norm(rk))
                norm_v = float(np.linalg.norm(rv))
                k_errs.append(float(np.linalg.norm(sk - rk)) / max(norm_k, 1e-12))
                v_errs.append(float(np.linalg.norm(sv - rv)) / max(norm_v, 1e-12))
        return {
            "k_rel_l2_mean": sum(k_errs) / len(k_errs),
            "v_rel_l2_mean": sum(v_errs) / len(v_errs),
            "k0_rel_l2": k_errs[0] if k_errs else None,
            "v0_rel_l2": v_errs[0] if v_errs else None,
            "n_layers": len(k_errs),
            "n_tokens": n,
            "k_rel_l2_per_layer": k_errs,
            "v_rel_l2_per_layer": v_errs,
        }
    except Exception as exc:
        return {"kv_error_exc": str(exc)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.environ.get("MODEL_QWEN25VL"))
    ap.add_argument("--task", default="vniah", choices=("vniah", "videomme", "lvb"))
    ap.add_argument("--mode", default="sample", choices=("sample", "full"))
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--offset", type=int, default=0, help="skip first N items (sharding)")
    ap.add_argument("--conc", type=int, default=2)
    ap.add_argument("--K", type=int, default=6)
    ap.add_argument("--dense", type=int, default=32)
    ap.add_argument("--gpu-util", type=float, default=0.88)
    ap.add_argument("--max-batched", type=int, default=16384)
    ap.add_argument("--async", dest="asyn", action="store_true")
    ap.add_argument("--probe-tokens", type=int, default=PROBE_TOKENS)
    ap.add_argument("--dump", action="store_true",
                    help="Enable KV dump (also set SCRVL_DUMP=1 to activate connector side)")
    ap.add_argument("--dump-dir", default=os.environ.get("SCRVL_DUMP_DIR", "/tmp/scr_dump"))
    ap.add_argument("--tag", default="fi-")
    ap.add_argument("--out", default="runs/fidelity.jsonl")
    a = ap.parse_args()

    if a.dump:
        os.environ["SCRVL_DUMP"] = "1"
        os.environ["SCRVL_DUMP_DIR"] = a.dump_dir

    from vllm import LLM, SamplingParams
    from vctx.bench.datasets import load_task, initial_segments
    from vctx.runtime import SYS, INTRO, N_SEGMENTS, LOC_PROMPT, ANSWER_PROMPT, question_text
    from vctx.policy import parse_selection, apply_edit
    from e2e_vctx import video_item

    items, banks, sizes, durs = load_task(a.task, a.mode)
    items = items[a.offset: a.offset + a.n]
    print(f"mode={a.mode} offset={a.offset} questions={len(items)} films={len({i['film'] for i in items})}", flush=True)

    llm = LLM(model=a.model, max_model_len=32768, block_size=16, gpu_memory_utilization=a.gpu_util,
              limit_mm_per_prompt={"video": 40}, max_num_batched_tokens=a.max_batched,
              max_num_seqs=max(a.conc * 3, 6), enable_prefix_caching=False,
              async_scheduling=bool(a.asyn),
              scheduler_cls="scr_vl_vllm.scheduler.SCRScheduler",
              kv_transfer_config={"kv_connector": "SCRConnector",
                                  "kv_connector_module_path": "scr_vl_vllm.connector",
                                  "kv_role": "kv_both"})
    tok = llm.get_tokenizer()

    def req(segs, text, sid=None, max_tokens=1, prompt_lp=0):
        r = {"prompt": SYS + INTRO.format(n=N_SEGMENTS) + "".join(
                s.label() + ": <|vision_start|><|video_pad|><|vision_end|>\n" for s in segs) + text,
             "multi_modal_data": {"video": [video_item(s, banks) for s in segs]},
             "multi_modal_uuids": {"video": [s.label() + "|" + s.content_key(sizes[s.film], "v")
                                             for s in segs]}}
        kw = dict(max_tokens=max_tokens, temperature=0, logprobs=5, prompt_logprobs=prompt_lp)
        if sid:
            kw["extra_args"] = {"scr_session": sid}
        return r, SamplingParams(**kw)

    def run(batch):
        reqs = [x[0] for x in batch]
        sps  = [x[1] for x in batch]
        return llm.generate(reqs, sps, use_tqdm=False)

    rows = []
    waves = [list(range(k, min(k + a.conc, len(items)))) for k in range(0, len(items), a.conc)]

    for wi, wave in enumerate(waves):
        # ---- wave 1: cold prefill + generate probe text -----------------------
        b1 = []
        for i in wave:
            it = items[i]
            segs = initial_segments(a.task, it, durs, 8)
            b1.append(req(segs, question_text(it) + LOC_PROMPT + "[", sid=f"{a.tag}q{i}",
                          max_tokens=24))
        outs1 = run(b1)

        # ---- parse selection, build edited segs and probe prompt -------------
        # For each q: probe text = generated continuation from P1 (before ANSWER_PROMPT)
        # We then teacher-force that text in both SCR and ref turns.
        b2_scr, b2_ref = [], []
        probe_meta = []   # (i, it, edited, probe_ids)
        for i, o1 in zip(wave, outs1):
            it = items[i]
            segs = initial_segments(a.task, it, durs, 8)
            sel = parse_selection("[" + o1.outputs[0].text, len(segs)) or []
            edited = apply_edit(segs, sel, a.dense) if sel else segs

            # probe: generate PROBE_TOKENS after the answer prompt from the reference cache.
            # We'll produce this in a separate mini-step below; for now assemble answer prompts.
            probe_meta.append((i, it, edited, sel))

        # ---- wave 2: generate probe text from reference (no session) ---------
        b_probe_ref = []
        for i, it, edited, sel in probe_meta:
            b_probe_ref.append(req(edited, question_text(it) + ANSWER_PROMPT,
                                   max_tokens=a.probe_tokens))
        probe_outs = run(b_probe_ref)

        # ---- wave 3: generate probe from SCR and ref ---------------------------
        b3_scr, b3_ref = [], []
        for i, it, edited, sel in probe_meta:
            b3_scr.append(req(edited, question_text(it) + ANSWER_PROMPT,
                              sid=f"{a.tag}q{i}", max_tokens=a.probe_tokens))
            b3_ref.append(req(edited, question_text(it) + ANSWER_PROMPT,
                              sid=f"{a.tag}q{i}_ref", max_tokens=a.probe_tokens))

        outs3_scr = run(b3_scr)
        outs3_ref = run(b3_ref)

        probe_ids_list = [[] for _ in probe_meta]

        # ---- compare --------------------------------------------------------
        for (i, it, edited, sel), probe_ids, o_scr, o_ref in zip(
                probe_meta, probe_ids_list, outs3_scr, outs3_ref):
            sid = f"{a.tag}q{i}"
            probe_m = {"n_tokens": 0}
            # outputs[0].logprobs is a list of {tok_id: Logprob} dicts, one per decode step
            lp_scr = o_scr.outputs[0].logprobs or []
            lp_ref = o_ref.outputs[0].logprobs or []
            toks_scr = o_scr.outputs[0].token_ids
            toks_ref = o_ref.outputs[0].token_ids
            if lp_ref and lp_scr:
                n_steps = min(len(lp_ref), len(lp_scr))
                ref_lps = [{tid: v.logprob for tid, v in (lp_ref[j] or {}).items()}
                           for j in range(n_steps)]
                scr_lps = [{tid: v.logprob for tid, v in (lp_scr[j] or {}).items()}
                           for j in range(n_steps)]
                # reference greedy tokens are the probe ids for NLL
                probe_ids = list(toks_ref[:n_steps])
                probe_m = _probe_metrics(ref_lps, scr_lps, probe_ids)
                probe_m["first_scr_tok"] = int(toks_scr[0]) if toks_scr else None
                probe_m["first_ref_tok"] = int(toks_ref[0]) if toks_ref else None

            kv_m = None
            if a.dump:
                ref_p = os.path.join(a.dump_dir, f"{sid}_ref.npz")
                scr_p = os.path.join(a.dump_dir, f"{sid}.npz")
                if os.path.exists(ref_p) and os.path.exists(scr_p):
                    kv_m = _kv_error(ref_p, scr_p)

            row = {"id": it["id"], "film": it["film"], "task": a.task, "wave": wi,
                   "sel_n": len(sel), "sid": sid, **probe_m}
            if kv_m:
                row.update({f"kv_{k}": v for k, v in kv_m.items()
                            if not isinstance(v, list)})
            rows.append(row)

        done = len(rows)
        if done:
            kl_vals = [r["kl_mean"] for r in rows if isinstance(r.get("kl_mean"), float)
                       and not math.isnan(r["kl_mean"])]
            nd_vals = [r["nll_delta"] for r in rows if isinstance(r.get("nll_delta"), float)]
            aa_vals = [r["argmax_agree"] for r in rows if isinstance(r.get("argmax_agree"), float)]
            kl_m = sum(kl_vals) / len(kl_vals) if kl_vals else float("nan")
            nd_m = sum(nd_vals) / len(nd_vals) if nd_vals else float("nan")
            aa_m = sum(aa_vals) / len(aa_vals) if aa_vals else float("nan")
            print(f"PROGRESS {done}/{len(items)} kl_mean={kl_m:.4f} "
                  f"nll_delta={nd_m:.4f} argmax_agree={aa_m:.4f}", flush=True)

    # flush any dump entries still queued at request end of the final wave
    llm.generate([{"prompt": "x"}], [SamplingParams(max_tokens=1, temperature=0)], use_tqdm=False)

    # ---- summary -------------------------------------------------------
    n = len(rows)
    kl_v = [r["kl_mean"] for r in rows if isinstance(r.get("kl_mean"), float)
            and not math.isnan(r["kl_mean"])]
    nd_v = [r["nll_delta"] for r in rows if isinstance(r.get("nll_delta"), float)]
    aa_v = [r["argmax_agree"] for r in rows if isinstance(r.get("argmax_agree"), float)]
    kv0  = [r["kv_k0_rel_l2"] for r in rows if "kv_k0_rel_l2" in r and r["kv_k0_rel_l2"] is not None]
    print(f"FIDELITY n={n} kl_mean={sum(kl_v)/len(kl_v):.4f} nll_delta={sum(nd_v)/len(nd_v):.4f} "
          f"argmax_agree={sum(aa_v)/len(aa_v):.4f}"
          + (f" k0_rel_l2={sum(kv0)/len(kv0):.2e}" if kv0 else ""), flush=True)

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w") as f:
        for r in rows:
            f.write(json.dumps({k: (v if not isinstance(v, float) or not math.isnan(v) else None)
                                for k, v in r.items()}) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

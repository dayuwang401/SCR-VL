"""The per-question loop shared by both tracks.

infra track: policy frozen to INFRA_TRACK_POLICY; every rebuilder in cfg["rebuilders"] (plus the exact reference) is
             run on the same edited context; records accuracy, agreement with the reference, latency, tokens, memory.
edit  track: rebuilder frozen to EDIT_TRACK_REBUILDER; records final accuracy only (no timing fields).
"""
import time
import zlib

import torch.nn.functional as F

from .. import policy as rule
from ..edit import INFRA_TRACK_POLICY, EditContext, make_policy
from ..infra import EDIT_TRACK_REBUILDER, REFERENCE, spec_label
from ..runtime import N_SEGMENTS
from . import results as R
from .datasets import initial_segments

TIMING_KEYS = ("latency", "vit_time", "peak_mem_gb")


def _seg_summary(segs):
    return [[s.seg_id, round(s.t0, 2), round(s.t1, 2), s.n_frames] for s in segs]


def _kl(ref, x):
    lr, lx = F.log_softmax(ref, -1), F.log_softmax(x, -1)
    return float((lr.exp() * (lr - lx)).sum())


def _stats(st):
    out = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in st.items() if k != "deltas"}
    out["llm_latency"] = round(st.get("latency", 0.0) - st.get("vit_time", 0.0), 4)
    return out


def validate(cfg):
    if cfg["track"] == "infra":
        if cfg["policy"] != INFRA_TRACK_POLICY or cfg["policy_params"]:
            raise ValueError(f"infra track freezes the edit policy to {INFRA_TRACK_POLICY!r} with default params")
        if not cfg["rebuilders"]:
            raise ValueError("infra track needs at least one --rebuilder")
    elif cfg["track"] == "edit":
        if cfg["rebuilders"] != [[EDIT_TRACK_REBUILDER, {}]]:
            raise ValueError(f"edit track freezes the infra to {EDIT_TRACK_REBUILDER!r}")
    else:
        raise ValueError(cfg["track"])


def run(cfg, backend, items, durs, out_dir, shard=0, num_shards=1, log=print):
    validate(cfg)
    R.open_run(out_dir, cfg)
    done = R.done_ids(out_dir)
    todo = [it for it in items if it["idx"] % num_shards == shard and it["id"] not in done]
    log(f"[{cfg['track']}/{cfg['mode']}/{cfg['task']}] shard {shard}/{num_shards}: {len(todo)} todo, {len(done)} done")
    pol = make_policy(cfg["policy"], **cfg["policy_params"])
    infra = cfg["track"] == "infra"
    specs = [tuple(x) for x in cfg["rebuilders"]]
    if infra and (REFERENCE, {}) not in [(n, p) for n, p in specs]:
        specs = [(REFERENCE, {})] + specs
    think = cfg["answer_think"]
    warm = True
    for it in todo:
        t_q = time.time()
        seed = zlib.crc32(it["id"].encode())
        backend.new_question()
        segs0 = initial_segments(cfg["task"], it, durs, cfg["init_frames"])
        blocks0 = backend.blocks(segs0, it)
        if warm:
            backend.warmup(blocks0)
            warm = False
        st0, s_init = backend.initial(blocks0)
        n_opt = len(it["options"])
        rec = {"id": it["id"], "idx": it["idx"], "answer": it["answer"], "n_options": n_opt,
               "tokens_init": backend.n_tokens(blocks0)}
        traj = {"id": it["id"], "question": it["question"], "options": it["options"], "answer": it["answer"],
                "initial_segments": _seg_summary(segs0), "config": {k: cfg[k] for k in R.CONFIG_KEYS}}
        if cfg["task"] == "vniah":
            orc = rule.oracle_selection(segs0)
            rec.update({"duration_min": int(it["duration"] // 60), "needle_frac": it["needle_frac"],
                        "needle_seen_init": any(s.has_needle() for s in segs0), "oracle_sel": orc})
            traj["needle"] = vars(it["needle"])
        if infra:
            rec["initial_stats"] = _stats(s_init)
        uni, _ = backend.answer(st0, n_opt, think, seed)
        rec["uniform"] = {"pred": uni["pred"], "correct": uni["pred"] == it["answer"], "opt_probs": uni["opt_probs"]}
        traj["uniform"] = uni

        n_probes = [0]

        def _probe(segments, prompt, max_new=32, max_think=0):
            n_probes[0] += 1
            return backend.probe(st0, backend.blocks(segments, it), prompt, max_new, max_think, seed + 100 + n_probes[0])

        ctx = EditContext(cfg["task"], it["question"], it["options"], segs0, N_SEGMENTS,
                          generate=lambda p, max_new=24: backend.generate(st0, p, max_new),
                          think=lambda p, max_think=1024, then="", max_after=24:
                          backend.think(st0, p, max_think, then, max_after, seed + 1),
                          probe=_probe)
        dec = pol.edit(ctx)
        dec.trace.setdefault("n_probes", n_probes[0])
        rec["n_probes"] = n_probes[0]
        rec.update({"selection": dec.selection, "parse_ok": dec.parse_ok})
        if cfg["task"] == "vniah":
            rec["loc_hit"] = bool(set(dec.selection) & set(rec["oracle_sel"]))
        traj["edit"] = {"selection": dec.selection, "parse_ok": dec.parse_ok, "trace": dec.trace,
                        "edited_segments": _seg_summary(dec.segments)}
        plans = [("edit", dec.segments)]
        if cfg["with_oracle"] and cfg["task"] == "vniah":
            plans.append(("oracle", rule.apply_edit(segs0, rec["oracle_sel"])))
        for plan, segs in plans:
            blocks = backend.blocks(segs, it)
            unchanged = backend.same(blocks0, blocks)
            rec[f"{plan}_tokens"] = backend.n_tokens(blocks)
            rec[f"{plan}_changed"] = not unchanged
            res, ref_logits = {}, None
            for name, params in specs:
                label = spec_label(name, params)
                if unchanged:
                    st, stt = st0, {}
                else:
                    st, stt = backend.rebuild(name, params, st0, blocks)
                a, lg = backend.answer(st, n_opt, think, seed)
                out = {"pred": a["pred"], "correct": a["pred"] == it["answer"], "opt_probs": a["opt_probs"]}
                if infra:
                    out["stats"] = _stats(stt) if stt else {}
                    if name == REFERENCE and not params:
                        ref_logits, ref_pred = lg, a["pred"]
                res[label] = (out, lg)
                traj.setdefault("answers", {}).setdefault(plan, {})[label] = {
                    **a, **({"stats": out.get("stats")} if infra else {})}
                if st is not st0:
                    del st
            if infra:
                for label, (out, lg) in res.items():
                    out["agree_ref"] = out["pred"] == ref_pred
                    out["kl_ref"] = _kl(ref_logits, lg) if not think else None
                rec[plan] = {label: out for label, (out, _) in res.items()}
            else:
                rec["final" if plan == "edit" else "oracle_final"] = next(iter(res.values()))[0]
        rec["cost"] = dict(backend.cost)      # 整道题所有调用的累计算力账
        if infra:
            rec["wall"] = round(time.time() - t_q, 2)
        R.write_record(out_dir, shard, rec)
        if cfg["save_traj"]:
            R.write_traj(out_dir, it["id"], traj)
        main = rec["final"]["correct"] if not infra else rec["edit"][spec_label(*specs[-1])]["correct"]
        log(f"  {it['id']} uni={rec['uniform']['correct']} sel={dec.selection} correct={main}")
        del st0
    return out_dir

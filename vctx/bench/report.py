"""Summaries per run and leaderboards per (track, mode)."""
import csv
import json
import os

import numpy as np

from . import results as R


def _ci(x, n=2000, seed=0):
    x = np.asarray(x, dtype=float)
    if not len(x):
        return [float("nan")] * 3
    m = np.random.default_rng(seed).choice(x, (n, len(x))).mean(1)
    return [float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def summarize_edit(recs):
    s = {"n": len(recs), "acc": _ci([r["final"]["correct"] for r in recs]),
         "acc_uniform": _ci([r["uniform"]["correct"] for r in recs]),
         "parse_ok": float(np.mean([r["parse_ok"] for r in recs])),
         "edited": float(np.mean([r["edit_changed"] for r in recs])),
         "n_probes": float(np.mean([r.get("n_probes", 0) for r in recs])),
         "edit_tokens": float(np.mean([r["edit_tokens"] for r in recs]))}
    if recs and "loc_hit" in recs[0]:
        s["loc_hit"] = float(np.mean([r["loc_hit"] for r in recs]))
    if recs and "oracle_final" in recs[0]:
        s["acc_oracle"] = _ci([r["oracle_final"]["correct"] for r in recs])
    return s


def summarize_infra(recs, plan="edit"):
    labels = list(recs[0][plan].keys()) if recs else []
    ref = labels[0] if labels else None
    out = {"n": len(recs), "acc_uniform": _ci([r["uniform"]["correct"] for r in recs]), "rebuilders": {}}
    for lb in labels:
        rows = [r[plan][lb] for r in recs]
        st = [x["stats"] for x in rows if x["stats"]]
        g = lambda k: float(np.mean([x.get(k, 0) for x in st])) if st else 0.0
        out["rebuilders"][lb] = {
            "acc": _ci([x["correct"] for x in rows]), "agree_ref": float(np.mean([x["agree_ref"] for x in rows])),
            "kl_ref": (float(np.mean([x["kl_ref"] for x in rows])) if rows and rows[0]["kl_ref"] is not None else None),
            "latency_s": g("latency"), "llm_latency_s": g("llm_latency"), "vit_s": g("vit_time"),
            "prefill_tokens": g("computed_tokens"), "relocated_tokens": g("relocated_tokens"),
            "peak_mem_gb": g("peak_mem_gb"), "n_rebuilt": len(st)}
    if ref:
        r0 = out["rebuilders"][ref]
        for lb, v in out["rebuilders"].items():
            v["delta_acc_vs_ref"] = v["acc"][0] - r0["acc"][0]
            v["speedup_vs_ref"] = r0["latency_s"] / v["latency_s"] if v["latency_s"] else None
            v["token_saving_vs_ref"] = 1 - v["prefill_tokens"] / r0["prefill_tokens"] if r0["prefill_tokens"] else None
    return out


def summarize_all(root=None, log=print):
    from .infra_report import summarize_all as infra_all
    root = root or R.RUNS
    boards = {}
    for track in ("infra", "edit"):
        for mode in ("dev", "sample", "full"):
            base = os.path.join(root, track, mode)
            if not os.path.isdir(base):
                continue
            for task in sorted(os.listdir(base)):
                for run in sorted(os.listdir(os.path.join(base, task))):
                    d = os.path.join(base, task, run)
                    recs = R.load_records(d)
                    if not recs:
                        continue
                    cfg = json.load(open(os.path.join(d, "config.json")))
                    s = summarize_edit(recs) if track == "edit" else summarize_infra(recs)
                    if track == "infra" and "oracle" in recs[0]:
                        s["oracle"] = summarize_infra(recs, "oracle")
                    s["config"] = cfg
                    json.dump(s, open(os.path.join(d, "summary.json"), "w"), indent=1)
                    rows = boards.setdefault((track, mode), [])
                    if track == "edit":
                        rows.append({"task": task, "run": run, "model": cfg["model"], "policy": cfg["policy"],
                                     "policy_params": json.dumps(cfg["policy_params"]), "n": s["n"],
                                     "acc": round(s["acc"][0], 4), "ci_lo": round(s["acc"][1], 4),
                                     "ci_hi": round(s["acc"][2], 4), "acc_uniform": round(s["acc_uniform"][0], 4),
                                     "loc_hit": round(s["loc_hit"], 4) if "loc_hit" in s else "",
                                     "parse_ok": round(s["parse_ok"], 4), "n_probes": round(s["n_probes"], 2),
                                     "edit_tokens": round(s["edit_tokens"])})
                    else:
                        for lb, v in s["rebuilders"].items():
                            rows.append({"task": task, "run": run, "model": cfg["model"], "rebuilder": lb,
                                         "n": s["n"], "acc": round(v["acc"][0], 4),
                                         "delta_acc_vs_ref": round(v["delta_acc_vs_ref"], 4),
                                         "agree_ref": round(v["agree_ref"], 4),
                                         "kl_ref": "" if v["kl_ref"] is None else round(v["kl_ref"], 5),
                                         "latency_s": round(v["latency_s"], 3),
                                         "llm_latency_s": round(v["llm_latency_s"], 3),
                                         "speedup_vs_ref": "" if v["speedup_vs_ref"] is None else round(v["speedup_vs_ref"], 3),
                                         "token_saving_vs_ref": "" if v["token_saving_vs_ref"] is None else round(v["token_saving_vs_ref"], 4),
                                         "peak_mem_gb": round(v["peak_mem_gb"], 2)})
                    log(f"{track}/{mode}/{task}/{run}: n={s['n']}")
    for mode, rows in infra_all(root, log).items():
        boards[("infra_eval", mode)] = rows
    for (track, mode), rows in boards.items():
        if track == "infra_eval":
            continue
        p = os.path.join(root, f"{track}_{mode}_leaderboard.csv")
        with open(p, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        log(f"wrote {p}")
    return boards

"""Aggregate infra-eval runs: per-run summary.json + results/runs/infra_eval_<mode>_leaderboard.csv.

Reported per rebuilder, averaged over traces, with the exact `full` recompute as reference:
  fidelity  k0_rel_l2 (layer-0 keys of relocated tokens; the M-RoPE-shift certificate), k_rel_l2 / v_rel_l2 (mean
            over layers, suffix region), kl (next token), topk_overlap, probe_nll_delta, probe_kl
  cost      prefill tokens, relocated tokens, TFLOPs, latency (total / LLM-only), peak memory
  derived   token_saving, flops_saving, speedup, and flops_per_nat = TFLOPs saved per nat of probe NLL lost
"""
import csv
import json
import os

import numpy as np

from ..infra import REFERENCE, spec_label
from . import results as R

REF = spec_label(REFERENCE, {})


def _m(xs):
    xs = [x for x in xs if x is not None]
    return float(np.mean(xs)) if xs else None


def _p(xs, q):
    xs = [x for x in xs if x is not None]
    return float(np.percentile(xs, q)) if xs else None


def summarize_run(recs):
    labels = list(recs[0]["rebuilders"].keys())
    out = {"n": len(recs), "tokens_old": _m([r["tokens_old"] for r in recs]),
           "tokens_new": _m([r["tokens_new"] for r in recs]),
           "prefix_tokens": _m([r["prefix_tokens"] for r in recs]),
           "n_survivors": _m([r["n_survivors"] for r in recs]), "rebuilders": {}}
    for lb in labels:
        rows = [r["rebuilders"][lb] for r in recs]
        c = lambda k: _m([x["cost"][k] for x in rows])
        d = {"cost": {k: c(k) for k in ("computed_tokens", "relocated_tokens", "reused_prefix_tokens", "vit_frames",
                                        "latency_s", "llm_latency_s", "vit_s", "peak_mem_gb")},
             "tflops": _m([x["cost"]["flops_total"] / 1e12 for x in rows]),
             "tflops_llm": _m([x["cost"]["flops_llm"] / 1e12 for x in rows]),
             "latency_p90": _p([x["cost"]["latency_s"] for x in rows], 90),
             "n_reloc": _m([x["n_reloc"] for x in rows]),
             "regions": {k: _m([x["regions"][k] for x in rows]) for k in rows[0]["regions"]}}
        if lb != REF:
            kv = [x["kv_suffix"] for x in rows if x.get("kv_suffix", {}).get("n_tokens")]
            if kv:
                d["kv_suffix"] = {"k_rel_l2_layer0": _m([x["k_rel_l2"][0] for x in kv]),
                                  "k_rel_l2_mean": _m([float(np.mean(x["k_rel_l2"])) for x in kv]),
                                  "v_rel_l2_mean": _m([float(np.mean(x["v_rel_l2"])) for x in kv]),
                                  "k_rel_l2_last": _m([x["k_rel_l2"][-1] for x in kv]),
                                  "per_layer_k": [_m([x["k_rel_l2"][i] for x in kv]) for i in
                                                  range(len(kv[0]["k_rel_l2"]))]}
            rel = [x["kv_relocated"] for x in rows if x.get("kv_relocated", {}).get("n_tokens")]
            if rel:
                d["kv_relocated"] = {"k_rel_l2_layer0": _m([x["k_rel_l2"][0] for x in rel]),
                                     "k_max_abs_layer0": _m([x["k_max_abs"][0] for x in rel]),
                                     "k_rel_l2_mean": _m([float(np.mean(x["k_rel_l2"])) for x in rel]),
                                     "v_rel_l2_mean": _m([float(np.mean(x["v_rel_l2"])) for x in rel]),
                                     "n_cases": len(rel)}
            d["dist"] = {"kl": _m([x["dist"]["kl"] for x in rows]), "kl_p90": _p([x["dist"]["kl"] for x in rows], 90),
                         "tv": _m([x["dist"]["tv"] for x in rows]),
                         "top1_same": _m([float(x["dist"]["top1_same"]) for x in rows]),
                         "topk_overlap": _m([x["dist"]["topk_overlap"] for x in rows])}
            pr = [x["probe"] for x in rows if "probe" in x]
            if pr:
                d["probe"] = {"nll_ref": _m([x["nll_ref"] for x in pr]), "nll_cand": _m([x["nll_cand"] for x in pr]),
                              "nll_delta": _m([x["nll_delta"] for x in pr]), "kl_mean": _m([x["kl_mean"] for x in pr]),
                              "argmax_agree": _m([x["argmax_agree"] for x in pr])}
            if any("correct" in x for x in rows):
                d["acc_crosscheck"] = _m([float(x["correct"]) for x in rows if "correct" in x])
        out["rebuilders"][lb] = d
    ref = out["rebuilders"][REF]
    floor = out["rebuilders"].get("prefix")        # exact in exact arithmetic -> its error is the bf16 noise floor
    for lb, d in out["rebuilders"].items():
        d["token_saving"] = 1 - d["cost"]["computed_tokens"] / ref["cost"]["computed_tokens"]
        d["flops_saving"] = 1 - d["tflops"] / ref["tflops"]
        d["speedup"] = ref["cost"]["latency_s"] / d["cost"]["latency_s"] if d["cost"]["latency_s"] else None
        d["llm_speedup"] = (ref["cost"]["llm_latency_s"] / d["cost"]["llm_latency_s"]
                            if d["cost"]["llm_latency_s"] else None)
        nd = (d.get("probe") or {}).get("nll_delta")
        d["tflops_saved_per_nat"] = ((ref["tflops"] - d["tflops"]) / nd) if nd and nd > 1e-9 else None
        if floor is not None and lb not in (REF, "prefix"):
            fk = _dig(floor, ("probe", "kl_mean"))
            fv = _dig(floor, ("kv_suffix", "k_rel_l2_mean"))
            ck, cv = _dig(d, ("probe", "kl_mean")), _dig(d, ("kv_suffix", "k_rel_l2_mean"))
            d["probe_kl_over_floor"] = (ck / fk) if (fk and ck is not None and fk > 1e-12) else None
            d["k_rel_l2_over_floor"] = (cv / fv) if (fv and cv is not None and fv > 1e-12) else None
    return out


def _row(task, run, cfg, s, lb, d):
    g = lambda *ks: (lambda v: v)(_dig(d, ks))
    return {"task": task, "pattern": cfg.get("pattern"), "run": run, "model": cfg["model"], "attn": cfg.get("attn"),
            "rebuilder": lb, "n": s["n"], "prefill_tok": round(d["cost"]["computed_tokens"]),
            "reloc_tok": round(d["cost"]["relocated_tokens"]), "tflops": round(d["tflops"], 1),
            "token_saving": round(d["token_saving"], 4), "flops_saving": round(d["flops_saving"], 4),
            "latency_s": round(d["cost"]["latency_s"], 3), "llm_latency_s": round(d["cost"]["llm_latency_s"], 3),
            "speedup": _r(d["speedup"]), "llm_speedup": _r(d["llm_speedup"]),
            "peak_mem_gb": round(d["cost"]["peak_mem_gb"], 2),
            "k0_rel_l2_reloc": _r(g("kv_relocated", "k_rel_l2_layer0"), 6),
            "k_rel_l2_mean": _r(g("kv_suffix", "k_rel_l2_mean"), 5),
            "v_rel_l2_mean": _r(g("kv_suffix", "v_rel_l2_mean"), 5),
            "kl": _r(g("dist", "kl"), 5), "top1_same": _r(g("dist", "top1_same")),
            "topk_overlap": _r(g("dist", "topk_overlap")),
            "probe_nll_delta": _r(g("probe", "nll_delta"), 5), "probe_kl": _r(g("probe", "kl_mean"), 5),
            "probe_argmax_agree": _r(g("probe", "argmax_agree")),
            "tflops_per_nat": _r(d.get("tflops_saved_per_nat"), 1),
            "probe_kl_over_floor": _r(d.get("probe_kl_over_floor"), 1),
            "k_err_over_floor": _r(d.get("k_rel_l2_over_floor"), 1),
            "acc_crosscheck": _r(d.get("acc_crosscheck"))}


def _dig(d, ks):
    for k in ks:
        d = (d or {}).get(k)
    return d


def _r(v, n=3):
    return "" if v is None else round(v, n)


def summarize_all(root=None, log=print):
    root = root or R.RUNS
    boards = {}
    for mode in ("sample", "full"):
        base = os.path.join(root, "infra_eval", mode)
        if not os.path.isdir(base):
            continue
        for task in sorted(os.listdir(base)):
            for run in sorted(os.listdir(os.path.join(base, task))):
                d = os.path.join(base, task, run)
                recs = R.load_records(d)
                if not recs:
                    continue
                cfg = json.load(open(os.path.join(d, "config.json")))
                s = summarize_run(recs)
                s["config"] = cfg
                json.dump(s, open(os.path.join(d, "summary.json"), "w"), indent=1)
                for lb, dd in s["rebuilders"].items():
                    boards.setdefault(mode, []).append(_row(task, run, cfg, s, lb, dd))
                log(f"infra_eval/{mode}/{task}/{run}: n={s['n']}")
    for mode, rows in boards.items():
        p = os.path.join(root, f"infra_eval_{mode}_leaderboard.csv")
        with open(p, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        log(f"wrote {p}")
    return boards

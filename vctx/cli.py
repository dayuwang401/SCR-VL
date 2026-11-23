"""vctx command line. Run from the repo root after `source env*.sh` (the env script selects the model and venv).

  python -m vctx.cli infra --task vniah --mode sample --rebuilder scr:K=6,r=0 [--save-traj]
  python -m vctx.cli edit  --task vniah --mode sample --policy v0 [--policy-arg k=v] [--save-traj]
  python -m vctx.cli trace --task vniah --mode sample --pattern v0        # freeze the edits once
  python -m vctx.cli infra-eval --task vniah --mode sample --pattern v0 --rebuilder scr:K=6,r=0
  python -m vctx.cli summarize
  python -m vctx.cli check-boundary --track edit [--base origin/main]
  python -m vctx.cli list
"""
import argparse
import json
import os
import sys

from . import runtime


def _common(p):
    p.add_argument("--task", choices=["vniah", "videomme", "lvb"], required=True)
    p.add_argument("--mode", choices=["dev", "sample", "full"], required=True,
                   help="dev = 48-question V-NIAH iteration set (vctx/splits/dev_v1.json); "
                        "sample = fixed subset (sample_v1.json); full = whole dataset")
    p.add_argument("--save-traj", action="store_true", help="write results/.../traj/<id>.json per question")
    p.add_argument("--run-name", default=None)
    p.add_argument("--think-answer", type=int, default=0,
                   help="reasoning budget (tokens) before answering; 0 = answer directly (default)")
    p.add_argument("--with-oracle", action="store_true", help="V-NIAH only: also evaluate the needle-oracle edit")
    p.add_argument("--init-frames", type=int, default=8)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--limit", type=int, default=0, help="debug: only the first N questions of the split")


def _kv(items):
    out = {}
    for s in items or []:
        k, _, v = s.partition("=")
        for cast in (int, float):
            try:
                v = cast(v)
                break
            except ValueError:
                pass
        out[k] = v
    return out


def build_parser():
    ap = argparse.ArgumentParser(prog="vctx")
    sub = ap.add_subparsers(dest="cmd", required=True)
    pi = sub.add_parser("infra", help="infra track: frozen edit policy v0; compare KV rebuild algorithms")
    _common(pi)
    pi.add_argument("--rebuilder", action="append", default=None,
                    help="rebuilder spec, repeatable, e.g. scr:K=6,r=0 (the exact 'full' reference is always added)")
    pe = sub.add_parser("edit", help="edit track: frozen infra (exact prefix rebuild); compare edit policies")
    _common(pe)
    pe.add_argument("--policy", required=True)
    pe.add_argument("--policy-arg", action="append", default=None, help="k=v passed to the policy constructor")
    pt = sub.add_parser("trace", help="record/synthesize frozen edit traces for infra-eval")
    pt.add_argument("--task", choices=["vniah", "videomme", "lvb"], required=True)
    pt.add_argument("--mode", choices=["sample", "full"], required=True)
    pt.add_argument("--pattern", required=True,
                    help="v0 (needs the model) or a synthetic pattern, e.g. delete_even:n=8, densify:k=2,f=32")
    pt.add_argument("--init-frames", type=int, default=8)
    pt.add_argument("--limit", type=int, default=0)
    pv = sub.add_parser("infra-eval", help="infra track, answer-free: replay traces and score cache fidelity + cost")
    pv.add_argument("--task", choices=["vniah", "videomme", "lvb"], required=True)
    pv.add_argument("--mode", choices=["sample", "full"], required=True)
    pv.add_argument("--pattern", default="v0")
    pv.add_argument("--rebuilder", action="append", default=None)
    pv.add_argument("--repeats", type=int, default=1, help="repeat each rebuild and keep the fastest (latency noise)")
    pv.add_argument("--no-probe", action="store_true", help="skip the continuation probe (faster)")
    pv.add_argument("--probe-tokens", type=int, default=32,
                    help="length of the reference continuation used as the probe target")
    pv.add_argument("--with-answer", action="store_true", help="also record the option prediction as a cross-check")
    pv.add_argument("--layers", default="", help="comma-separated layer indices for the KV error (default: all)")
    pv.add_argument("--trace-file", default=None)
    pv.add_argument("--run-name", default=None)
    pv.add_argument("--shard", type=int, default=0)
    pv.add_argument("--num-shards", type=int, default=1)
    pv.add_argument("--device", default="cuda:0")
    pv.add_argument("--limit", type=int, default=0)
    sub.add_parser("summarize", help="write summary.json per run and leaderboards per track/mode")
    pb = sub.add_parser("check-boundary", help="list changed files outside a track's own area")
    pb.add_argument("--track", choices=["infra", "edit"], required=True)
    pb.add_argument("--base", default="origin/main")
    sub.add_parser("list", help="list tasks, sample sizes, policies and rebuilders")
    return ap


def make_config(args):
    from .bench.datasets import load_split
    from .edit import INFRA_TRACK_POLICY
    from .infra import EDIT_TRACK_REBUILDER, parse_spec
    if args.cmd == "infra":
        rebuilders = [list(parse_spec(s)) for s in (args.rebuilder or ["scr:K=6,r=0"])]
        policy, params = INFRA_TRACK_POLICY, {}
    else:
        rebuilders = [[EDIT_TRACK_REBUILDER, {}]]
        policy, params = args.policy, _kv(args.policy_arg)
    import transformers
    return {"track": args.cmd, "mode": args.mode, "task": args.task,
            "model": os.path.basename(runtime.MODEL_PATH.rstrip("/")), "family": runtime.FAMILY,
            "attn": runtime.ATTN, "transformers": transformers.__version__,
            "policy": policy, "policy_params": params, "rebuilders": rebuilders,
            "answer_think": args.think_answer, "init_frames": args.init_frames,
            "with_oracle": bool(args.with_oracle and args.task == "vniah"), "save_traj": args.save_traj,
            "split_version": load_split(args.mode)["version"]}


def default_run_name(cfg):
    from .bench.results import safe_name
    from .infra import spec_label
    if cfg["track"] == "edit":
        tail = cfg["policy"] + "".join(f"_{k}={v}" for k, v in sorted(cfg["policy_params"].items()))
    else:
        tail = "+".join(spec_label(n, p) for n, p in cfg["rebuilders"])
    if cfg["init_frames"] != 8:
        tail += f"_init{cfg['init_frames']}"
    if cfg["answer_think"]:
        tail += f"_think{cfg['answer_think']}"
    if cfg["attn"] != "sdpa":
        tail += f"_{cfg['attn']}"
    return safe_name(f"{cfg['model']}__{tail}")


def run_infra_eval(args, engine_factory=None):
    import transformers

    from .bench import infra_eval, results as R
    from .bench.datasets import load_task
    from .infra import parse_spec, traces as T
    specs = [list(parse_spec(s)) for s in (args.rebuilder or ["scr:K=6,r=0"])]
    model = os.path.basename(runtime.MODEL_PATH.rstrip("/"))
    path = args.trace_file or T.trace_path(runtime.ROOT, args.task, args.mode, args.pattern,
                                           model if args.pattern.startswith("v0") else None)
    if not os.path.exists(path):
        raise SystemExit(f"no trace file {path}\nrun: python -m vctx.cli trace --task {args.task} "
                         f"--mode {args.mode} --pattern {args.pattern}")
    recs = T.load(path)
    if args.limit:
        recs = recs[:args.limit]
    items, banks, sizes, durs = load_task(args.task, args.mode)
    by_id = {it["id"]: it for it in items}
    missing = [r["id"] for r in recs if r["id"] not in by_id]
    if missing:
        raise SystemExit(f"{len(missing)} trace ids are not in {args.task}/{args.mode}, e.g. {missing[:3]}")
    cfg = {"track": "infra_eval", "mode": args.mode, "task": args.task, "pattern": args.pattern,
           "trace_file": os.path.relpath(path, runtime.ROOT), "n_traces": len(recs),
           "model": model, "family": runtime.FAMILY, "attn": runtime.ATTN,
           "transformers": transformers.__version__, "policy": "(frozen, from trace)", "policy_params": {},
           "rebuilders": specs, "answer_think": 0, "init_frames": 8,
           "with_oracle": False, "save_traj": False, "split_version": T.parse_pattern(args.pattern)[0], "pattern_args": T.parse_pattern(args.pattern)[1],
           "repeats": args.repeats, "probe": not args.no_probe, "probe_tokens": args.probe_tokens, "with_answer": args.with_answer,
           "layers": [int(x) for x in args.layers.split(",") if x] or None}
    name = args.run_name or R.safe_name(f"{model}__{'+'.join(spec_label_of(s) for s in specs)}"
                                        + (f"_{runtime.ATTN}" if runtime.ATTN != "sdpa" else ""))
    out = R.run_dir("infra_eval", args.mode, f"{args.task}_{T.parse_pattern(args.pattern)[0]}", name)
    if engine_factory is None:
        from .runtime import load_model, make_engine
        model_obj, proc = load_model(args.device)
        engine = make_engine(model_obj, proc, banks, sizes)
    else:
        engine = engine_factory(banks, sizes)
    infra_eval.run(cfg, engine, recs, by_id, out, args.shard, args.num_shards)
    print(out)
    return 0


def spec_label_of(spec):
    from .infra import spec_label
    return spec_label(spec[0], spec[1])


def main(argv=None, backend_factory=None):
    args = build_parser().parse_args(argv)
    if args.cmd == "trace":
        from scripts import make_traces
        make_traces.main(args.task, args.mode, args.pattern, args.init_frames, args.limit)
        return 0
    if args.cmd == "infra-eval":
        return run_infra_eval(args, backend_factory)
    if args.cmd == "summarize":
        from .bench.report import summarize_all
        summarize_all()
        return 0
    if args.cmd == "check-boundary":
        from .bench.boundary import changed_files, violations
        bad = violations(args.track, changed_files(args.base, cwd=runtime.ROOT))
        print("\n".join(bad) if bad else "OK: all changes are inside the " + args.track + " track")
        return 1 if bad else 0
    if args.cmd == "list":
        from .bench.datasets import load_split
        from .edit import POLICIES
        from .infra import REBUILDERS
        sp, dv = load_split("sample"), load_split("dev")
        print(json.dumps({"dev_sizes": {t: len(dv[t]) for t in ("vniah", "videomme", "lvb")},
                          "sample_sizes": {t: len(sp[t]) for t in ("vniah", "videomme", "lvb")},
                          "full_sizes": sp["full_sizes"], "policies": sorted(POLICIES),
                          "rebuilders": sorted(REBUILDERS)}, indent=1))
        return 0
    from .bench import results as R
    from .bench.datasets import load_task
    from .bench.runner import run, validate
    cfg = make_config(args)
    validate(cfg)
    items, banks, sizes, durs = load_task(args.task, args.mode)
    if args.limit:
        items = items[:args.limit]
    out = R.run_dir(cfg["track"], cfg["mode"], cfg["task"], args.run_name or default_run_name(cfg))
    if backend_factory is None:
        from .bench.backend import Backend
        backend = Backend(banks, sizes, args.device)
    else:
        backend = backend_factory(banks, sizes)
    run(cfg, backend, items, durs, out, args.shard, args.num_shards)
    print(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())

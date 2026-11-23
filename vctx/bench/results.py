"""Result layout (sample and full results are never mixed):

results/runs/<track>/<mode>/<task>/<run_name>/
    config.json             frozen run configuration (a resumed run must match it)
    records_shard<i>.jsonl  one line per question (resumable)
    traj/<question_id>.json full trajectories (only with --save-traj)
    summary.json            written by `vctx summarize`
results/runs/<track>_<mode>_leaderboard.csv
"""
import json
import os
import re

from ..runtime import ROOT

RUNS = os.path.join(ROOT, "results", "runs")
CONFIG_KEYS = ("track", "mode", "task", "model", "family", "policy", "policy_params", "rebuilders", "answer_think",
               "init_frames", "with_oracle", "split_version")


def run_dir(track, mode, task, run_name, root=None):
    return os.path.join(root or RUNS, track, mode, task, run_name)


def safe_name(s):
    return re.sub(r"[^A-Za-z0-9._+=-]+", "_", s)


def open_run(d, cfg):
    os.makedirs(d, exist_ok=True)
    p = os.path.join(d, "config.json")
    if os.path.exists(p):
        old = json.load(open(p))
        diff = {k: (old.get(k), cfg.get(k)) for k in CONFIG_KEYS if old.get(k) != cfg.get(k)}
        if diff:
            raise RuntimeError(f"run dir {d} exists with a different config: {diff}. Use another --run-name.")
    else:
        json.dump(cfg, open(p, "w"), indent=1)


def done_ids(d):
    out = set()
    for f in os.listdir(d) if os.path.isdir(d) else []:
        if f.startswith("records_shard") and f.endswith(".jsonl"):
            for line in open(os.path.join(d, f)):
                try:
                    out.add(json.loads(line)["id"])
                except Exception:
                    pass
    return out


def write_record(d, shard, rec):
    with open(os.path.join(d, f"records_shard{shard}.jsonl"), "a") as f:
        f.write(json.dumps(rec) + "\n")


def write_traj(d, qid, traj):
    os.makedirs(os.path.join(d, "traj"), exist_ok=True)
    json.dump(traj, open(os.path.join(d, "traj", f"{safe_name(qid)}.json"), "w"), indent=1, default=str)


def load_records(d):
    recs, seen = [], set()
    for f in sorted(os.listdir(d)):
        if f.startswith("records_shard") and f.endswith(".jsonl"):
            for line in open(os.path.join(d, f)):
                if line.strip():
                    r = json.loads(line)
                    if r["id"] not in seen:
                        seen.add(r["id"])
                        recs.append(r)
    return recs

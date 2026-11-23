"""CPU tests for the two-track harness: fixed sample split, frozen components, result layout, trajectories, plugins.
Run: source env.sh && $PY -m pytest -q tests/test_tracks.py   (no GPU needed; needs the frame-bank metadata in data/)."""
import csv
import hashlib
import json
import os

import pytest

from fakes import FakeBackend
from vctx import cli
from vctx.bench import results as R
from vctx.bench.boundary import classify, violations
from vctx.bench.datasets import SPLIT_FILE, load_split, load_task

SPLIT_SHA256 = "0d811cba3426c58e870ed6af2f11aef1b840db41910eee3f27ab4a724cadf560"


@pytest.fixture
def runs(tmp_path, monkeypatch):
    try:
        load_task("vniah", "sample")
    except RuntimeError as e:  # frame banks not built on this machine (see README, "Data")
        pytest.skip(str(e))
    monkeypatch.setattr(R, "RUNS", str(tmp_path / "runs"))
    return tmp_path / "runs"


def run_cli(argv, **kw):
    return cli.main(argv, backend_factory=lambda banks, sizes: FakeBackend(**kw))


def test_sample_split_is_fixed():
    assert hashlib.sha256(open(SPLIT_FILE, "rb").read()).hexdigest() == SPLIT_SHA256, \
        "sample_v1.json changed; create sample_v2.json instead of editing it"
    sp = load_split()
    assert sp["version"] == "sample_v1"
    assert (len(sp["vniah"]), len(sp["videomme"]), len(sp["lvb"])) == (90, 30, 30)
    for t in ("vniah", "videomme", "lvb"):
        assert len(set(sp[t])) == len(sp[t])


@pytest.mark.parametrize("task", ["vniah", "videomme", "lvb"])
def test_modes_select_subset(task):
    try:
        full, *_ = load_task(task, "full")
        samp, *_ = load_task(task, "sample")
    except Exception as e:  # data for this task not present on this machine
        pytest.skip(str(e))
    ids = {x["id"] for x in full}
    if len(full) < load_split()["full_sizes"][task]:
        pytest.skip(f"only {len(full)} {task} questions available locally (sample-only machine)")
    assert len(full) == load_split()["full_sizes"][task]
    assert {x["id"] for x in samp} == set(load_split()[task]) and {x["id"] for x in samp} <= ids
    assert [x["idx"] for x in samp] == sorted(x["idx"] for x in samp)  # full-set order kept


def test_infra_track_freezes_policy():
    with pytest.raises(SystemExit):  # the infra sub-command has no --policy option at all
        cli.build_parser().parse_args(["infra", "--task", "vniah", "--mode", "sample", "--policy", "v1"])
    args = cli.build_parser().parse_args(["infra", "--task", "vniah", "--mode", "sample"])
    cfg = cli.make_config(args)
    assert cfg["policy"] == "v0" and cfg["policy_params"] == {}
    assert cfg["rebuilders"] == [["scr", {"K": 6, "r": 0}]]


def test_edit_track_freezes_infra():
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["edit", "--task", "vniah", "--mode", "sample", "--policy", "v0",
                                       "--rebuilder", "scr"])
    cfg = cli.make_config(cli.build_parser().parse_args(["edit", "--task", "vniah", "--mode", "sample",
                                                         "--policy", "v0"]))
    assert cfg["rebuilders"] == [["prefix", {}]]


def _records(d):
    return R.load_records(str(d))


def test_edit_run_records_score_only_and_resumes(runs):
    argv = ["edit", "--task", "vniah", "--mode", "sample", "--policy", "v0", "--limit", "3", "--run-name", "t"]
    assert run_cli(argv) == 0
    d = runs / "edit" / "sample" / "vniah" / "t"
    recs = _records(d)
    assert len(recs) == 3
    for r in recs:
        assert "final" in r and "correct" in r["final"]
        assert "stats" not in json.dumps(r) and "latency" not in json.dumps(r)   # no timing in the edit track
        assert r["selection"] == [1, 3]
    assert not (d / "traj").exists()
    run_cli(argv)                                   # resume: nothing new
    assert len(_records(d)) == 3


def test_infra_run_records_latency_and_reference(runs):
    argv = ["infra", "--task", "vniah", "--mode", "sample", "--rebuilder", "scr:K=6,r=0", "--rebuilder", "prefix",
            "--limit", "2", "--with-oracle", "--run-name", "t"]
    assert run_cli(argv) == 0
    recs = _records(runs / "infra" / "sample" / "vniah" / "t")
    for r in recs:
        assert list(r["edit"]) == ["full", "scr:K=6,r=0", "prefix"]          # exact reference first
        assert r["edit"]["full"]["agree_ref"] is True and r["edit"]["full"]["kl_ref"] == 0
        for lb in r["edit"]:
            assert "latency" in r["edit"][lb]["stats"] and "llm_latency" in r["edit"][lb]["stats"]
        assert "oracle" in r


def test_sample_and_full_are_separated(runs):
    run_cli(["edit", "--task", "vniah", "--mode", "sample", "--policy", "v0", "--limit", "2", "--run-name", "x"])
    run_cli(["edit", "--task", "vniah", "--mode", "full", "--policy", "v0", "--limit", "2", "--run-name", "x"])
    run_cli(["infra", "--task", "vniah", "--mode", "sample", "--limit", "2", "--run-name", "x"])
    assert (runs / "edit" / "sample" / "vniah" / "x").is_dir() and (runs / "edit" / "full" / "vniah" / "x").is_dir()
    from vctx.bench.report import summarize_all
    boards = summarize_all(str(runs), log=lambda *a: None)
    assert set(boards) == {("edit", "sample"), ("edit", "full"), ("infra", "sample")}
    rows = list(csv.DictReader(open(runs / "edit_sample_leaderboard.csv")))
    assert rows[0]["policy"] == "v0" and int(rows[0]["n"]) == 2
    rows = list(csv.DictReader(open(runs / "infra_sample_leaderboard.csv")))
    assert {r["rebuilder"] for r in rows} == {"full", "scr:K=6,r=0"}
    s = json.load(open(runs / "infra" / "sample" / "vniah" / "x" / "summary.json"))
    assert s["rebuilders"]["scr:K=6,r=0"]["speedup_vs_ref"] == pytest.approx(2.0)


def test_config_mismatch_is_rejected(runs):
    run_cli(["edit", "--task", "vniah", "--mode", "sample", "--policy", "v0", "--limit", "1", "--run-name", "y"])
    with pytest.raises(RuntimeError):
        run_cli(["edit", "--task", "vniah", "--mode", "sample", "--policy", "v0_think", "--limit", "1",
                 "--run-name", "y"])


def test_trajectories(runs):
    run_cli(["edit", "--task", "vniah", "--mode", "sample", "--policy", "v0", "--limit", "2", "--save-traj",
             "--run-name", "z"])
    tdir = runs / "edit" / "sample" / "vniah" / "z" / "traj"
    files = sorted(os.listdir(tdir))
    assert len(files) == 2
    t = json.load(open(tdir / files[0]))
    for k in ("question", "options", "initial_segments", "uniform", "edit", "needle", "config"):
        assert k in t
    assert t["edit"]["trace"]["loc_output"] == "[1, 3]"
    assert len(t["initial_segments"]) == 32 and t["edit"]["edited_segments"]
    assert set(t["answers"]["edit"]) == {"prefix"} and "opt_probs" in t["answers"]["edit"]["prefix"]


def test_policy_plugin(runs):
    from vctx.edit import EditDecision, POLICIES, register

    @register
    class KeepFirstHalf:
        name = "test_keep_first_half"

        def __init__(self, n=16):
            self.n = n

        def edit(self, ctx):
            return EditDecision(ctx.segments[:self.n], [], True, {"kept": self.n})
    try:
        run_cli(["edit", "--task", "vniah", "--mode", "sample", "--policy", "test_keep_first_half",
                 "--policy-arg", "n=8", "--limit", "1", "--run-name", "p"])
        r = _records(runs / "edit" / "sample" / "vniah" / "p")[0]
        assert r["edit_tokens"] == 80 and r["edit_changed"]
    finally:
        POLICIES.pop("test_keep_first_half")


def test_boundary_rules():
    assert classify("vctx/edit/policies/my_rule.py") == "edit"
    assert classify("vctx/infra/contrib.py") == "infra" and classify("vctx/kvops.py") == "infra"
    assert classify("vctx/bench/runner.py") == "shared"
    assert violations("edit", ["vctx/edit/policies/a.py", "results/runs/edit/x.json"]) == []
    assert violations("edit", ["vctx/kvops.py", "vctx/bench/runner.py"]) == ["vctx/kvops.py", "vctx/bench/runner.py"]
    assert violations("infra", ["vctx/infra/contrib.py", "vctx/engine.py"]) == []
    assert violations("infra", ["vctx/edit/policies/v0.py"]) == ["vctx/edit/policies/v0.py"]


def test_cost_accounting_counts_every_call(runs):
    """算力账必须覆盖整道题的所有调用（含 probe），否则无法和 baseline 公平比较。"""
    run_cli(["edit", "--task", "vniah", "--mode", "dev", "--policy", "scan", "--policy-arg", "w=8",
             "--limit", "1", "--run-name", "cost"])
    r = _records(runs / "edit" / "dev" / "vniah" / "cost")[0]
    assert set(r["cost"]) >= {"prefill_tokens", "attn_ctx", "vit_frames", "llm_calls"}
    # 1 次初始 prefill + 4 次 probe（w=8 -> 4 个窗口，假 backend 一律回 UNKNOWN）+ 最终重建
    assert r["n_probes"] == 4 and r["cost"]["llm_calls"] >= 1 + 4
    assert r["cost"]["prefill_tokens"] >= 100


def test_noop_policy_is_iso_compute_baseline(runs):
    run_cli(["edit", "--task", "vniah", "--mode", "dev", "--policy", "noop", "--limit", "1", "--run-name", "noop"])
    r = _records(runs / "edit" / "dev" / "vniah" / "noop")[0]
    assert r["n_probes"] == 0 and not r["edit_changed"] and r["final"]["pred"] == r["uniform"]["pred"]

"""CPU tests for the infra-eval harness: trace patterns, region split, resume, aggregation, boundary."""
import json
import os
from types import SimpleNamespace

import pytest
import torch

from vctx.bench import infra_eval as IE
from vctx.bench import results as R
from vctx.bench.infra_report import summarize_all, summarize_run
from vctx.infra import traces as T
from vctx.segments import make_segments


def segs(n=12, frames=8):
    return make_segments("film", 0.0, 1200.0, n, frames)


def test_pattern_parsing_and_roundtrip():
    assert T.parse_pattern("densify:k=2,f=32") == ("densify", {"k": 2, "f": 32})
    with pytest.raises(KeyError):
        T.parse_pattern("nope")
    s = segs()[3]
    assert T.seg_from_json(json.loads(json.dumps(T.seg_to_json(s)))) == s


@pytest.mark.parametrize("spec,check", [
    ("tail:n=2", lambda old, new, sel: [s.seg_id for s in new] == [s.seg_id for s in old[:-2]]),
    ("delete_even:n=4", lambda old, new, sel: [s.seg_id for s in new] == [1, 3, 5, 7, 9, 10, 11, 12]),
    ("delete_front:n=3", lambda old, new, sel: [s.seg_id for s in new] == [1, 5, 6, 7, 8, 9, 10, 11, 12]),
    ("densify:k=2,f=32", lambda old, new, sel: sel == [7, 8] and [s.n_frames for s in new].count(32) == 2
     and len(new) == len(old)),
    ("mixed:k=1,n=3", lambda old, new, sel: sel == [7] and len(new) < len(old)),
    ("shuffle:seed=1", lambda old, new, sel: sorted(s.seg_id for s in new) == sorted(s.seg_id for s in old)
     and [s.seg_id for s in new] != [s.seg_id for s in old] and new[0].seg_id == 1),
])
def test_synthetic_patterns(spec, check):
    name, kw = T.parse_pattern(spec)
    old = segs()
    new, sel = T.synth(name, old, **kw)
    assert check(old, new, sel), [s.seg_id for s in new]


def test_tail_pattern_moves_nothing():
    """Sanity case: deleting only the tail must leave every survivor at the same position."""
    from vctx.positions import block_slices
    old = segs()
    new, _ = T.synth("tail", old, n=2)
    fake = lambda ss: [SimpleNamespace(ids=torch.zeros(10), kind="seg", seg=s, key=s.seg_id) for s in ss]
    so, sn = block_slices(fake(old)), block_slices(fake(new))
    assert so[:len(sn)] == sn


def test_region_split_is_a_partition():
    blocks = [SimpleNamespace(kind="text", key="sys", seg=None)] + \
             [SimpleNamespace(kind="seg", key=i, seg=SimpleNamespace(seg_id=i)) for i in range(1, 6)]
    slices = [(0, 10)] + [(10 + 20 * i, 30 + 20 * i) for i in range(5)]
    rg = IE._region_ranges(blocks, slices, 2, {3, 5})
    assert rg["prefix"] == [(0, 30)]
    assert rg["relocated"] == [(50, 70), (90, 110)]
    assert rg["recomputed"] == [(30, 50), (70, 90)]
    tot = sum(b - a for k in ("prefix", "relocated", "recomputed") for a, b in rg[k])
    assert tot == slices[-1][1] == sum(b - a for a, b in rg["suffix"]) + 30


REC = {"id": "q1", "pattern": "v0", "selection": [3], "tokens_old": 100, "tokens_new": 80, "prefix_tokens": 10,
       "first_changed_block": 1, "n_segments_old": 5, "n_segments_new": 4, "n_survivors": 3,
       "init_stats": {"latency_s": 1.0},
       "rebuilders": {
           "full": {"cost": {"computed_tokens": 80, "relocated_tokens": 0, "reused_prefix_tokens": 0,
                             "vit_frames": 40, "latency_s": 2.0, "llm_latency_s": 1.0, "vit_s": 1.0,
                             "peak_mem_gb": 20.0, "flops_total": 4e12, "flops_llm": 3e12},
                    "regions": {"prefix": 0, "relocated": 0, "recomputed": 80, "suffix": 80}, "n_reloc": 0},
           "scr:K=6,r=0": {"cost": {"computed_tokens": 40, "relocated_tokens": 30, "reused_prefix_tokens": 10,
                                    "vit_frames": 10, "latency_s": 1.0, "llm_latency_s": 0.5, "vit_s": 0.5,
                                    "peak_mem_gb": 19.0, "flops_total": 2e12, "flops_llm": 1.5e12},
                           "regions": {"prefix": 10, "relocated": 30, "recomputed": 40, "suffix": 70}, "n_reloc": 2,
                           "kv_suffix": {"n_tokens": 70, "k_rel_l2": [0.003, 0.02], "v_rel_l2": [0.0, 0.01],
                                         "k_max_abs": [1.0, 2.0], "v_max_abs": [0.0, 1.0]},
                           "kv_relocated": {"n_tokens": 30, "k_rel_l2": [0.003, 0.02], "v_rel_l2": [0.0, 0.01],
                                            "k_max_abs": [1.0, 2.0], "v_max_abs": [0.0, 1.0]},
                           "dist": {"kl": 0.005, "tv": 0.01, "top1_same": True, "topk_overlap": 1.0,
                                    "rank_of_ref_top1": 0},
                           "probe": {"n_tokens": 20, "nll_ref": 2.0, "nll_cand": 2.1, "nll_delta": 0.1,
                                     "kl_mean": 0.02, "kl_max": 0.1, "argmax_agree": 0.95}}}}


def test_summarize_run_derives_savings_and_fidelity():
    s = summarize_run([REC, {**REC, "id": "q2"}])
    assert s["n"] == 2
    d = s["rebuilders"]["scr:K=6,r=0"]
    assert d["token_saving"] == pytest.approx(0.5) and d["flops_saving"] == pytest.approx(0.5)
    assert d["speedup"] == pytest.approx(2.0) and d["llm_speedup"] == pytest.approx(2.0)
    assert d["kv_relocated"]["k_rel_l2_layer0"] == pytest.approx(0.003)
    assert d["kv_suffix"]["k_rel_l2_mean"] == pytest.approx(0.0115)
    assert d["probe"]["nll_delta"] == pytest.approx(0.1)
    assert d["tflops_saved_per_nat"] == pytest.approx((4 - 2) / 0.1)
    ref = s["rebuilders"]["full"]
    assert ref["token_saving"] == 0 and "dist" not in ref     # the reference is never scored against itself


def test_noise_floor_is_relative_to_exact_prefix():
    """`prefix` is exact in exact arithmetic, so its error is the bf16 noise floor every candidate is judged against."""
    rec = json.loads(json.dumps(REC))
    rec["rebuilders"]["prefix"] = {
        "cost": {k: 0 for k in ("computed_tokens", "relocated_tokens", "reused_prefix_tokens", "vit_frames",
                                "latency_s", "llm_latency_s", "vit_s", "peak_mem_gb")},
        "regions": {"prefix": 0, "relocated": 0, "recomputed": 0, "suffix": 0}, "n_reloc": 0,
        "kv_suffix": {"n_tokens": 10, "k_rel_l2": [0.001, 0.001], "v_rel_l2": [0.0, 0.0],
                      "k_max_abs": [0.0, 0.0], "v_max_abs": [0.0, 0.0]},
        "dist": {"kl": 0.0, "tv": 0.0, "top1_same": True, "topk_overlap": 1.0, "rank_of_ref_top1": 0},
        "probe": {"n_tokens": 20, "nll_ref": 2.0, "nll_cand": 2.0, "nll_delta": 0.0, "kl_mean": 0.002,
                  "kl_max": 0.01, "argmax_agree": 1.0}}
    rec["rebuilders"]["prefix"]["cost"].update({"flops_total": 4e12, "flops_llm": 3e12, "latency_s": 2.0,
                                                "llm_latency_s": 1.0})
    d = summarize_run([rec])["rebuilders"]["scr:K=6,r=0"]
    assert d["probe_kl_over_floor"] == pytest.approx(10.0)      # 0.02 / 0.002
    assert d["k_rel_l2_over_floor"] == pytest.approx(11.5)      # 0.0115 / 0.001


def test_leaderboard_separates_modes_and_resumes(tmp_path, monkeypatch):
    monkeypatch.setattr(R, "RUNS", str(tmp_path))
    for mode in ("sample", "full"):
        d = R.run_dir("infra_eval", mode, "vniah_v0", "m", root=str(tmp_path))
        cfg = {"track": "infra_eval", "mode": mode, "task": "vniah", "pattern": "v0", "model": "M", "attn": "sdpa",
               "policy": "(frozen, from trace)", "policy_params": {}, "rebuilders": [["scr", {}]], "answer_think": 0,
               "init_frames": 8, "with_oracle": False, "split_version": "v0"}
        R.open_run(d, cfg)
        R.write_record(d, 0, REC)
        assert R.done_ids(d) == {"q1"}                        # resume skips finished traces
        R.write_record(d, 0, {**REC, "id": "q2"})
    boards = summarize_all(str(tmp_path), log=lambda *a: None)
    assert set(boards) == {"sample", "full"}
    import csv
    rows = list(csv.DictReader(open(tmp_path / "infra_eval_sample_leaderboard.csv")))
    assert {r["rebuilder"] for r in rows} == {"full", "scr:K=6,r=0"}
    scr = next(r for r in rows if r["rebuilder"].startswith("scr"))
    assert scr["token_saving"] == "0.5" and scr["k0_rel_l2_reloc"] == "0.003" and scr["probe_nll_delta"] == "0.1"
    assert scr["kl"] == "0.005" and scr["n"] == "2"


def test_infra_eval_is_inside_the_infra_track():
    from vctx.bench.boundary import classify, violations
    assert classify("vctx/infra/metrics.py") == "infra" and classify("vctx/infra/traces.py") == "infra"
    assert classify("tests/infra/test_infra_eval.py") == "infra"
    assert violations("infra", ["vctx/infra/metrics.py", "tests/infra/test_metrics.py"]) == []

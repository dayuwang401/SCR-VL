"""End-to-end CLI check with the real model on 1 sample question per track (GPU, ~2 min).
Run: source env.sh && CUDA_VISIBLE_DEVICES=0 $PY -m pytest -q tests/test_cli_gpu.py"""
import json

import pytest

from vctx import cli
from vctx.bench import results as R

pytestmark = pytest.mark.gpu


@pytest.fixture
def runs(tmp_path, monkeypatch):
    monkeypatch.setattr(R, "RUNS", str(tmp_path / "runs"))
    return tmp_path / "runs"


def test_both_tracks_end_to_end(runs):
    assert cli.main(["edit", "--task", "vniah", "--mode", "sample", "--policy", "v0", "--limit", "1",
                     "--save-traj", "--run-name", "g"]) == 0
    r = R.load_records(str(runs / "edit" / "sample" / "vniah" / "g"))[0]
    assert r["final"]["pred"] in "ABCD" and "stats" not in r["final"]
    t = json.load(open(next((runs / "edit" / "sample" / "vniah" / "g" / "traj").iterdir())))
    assert t["edit"]["trace"]["loc_output"].startswith("[") and t["uniform"]["top_tokens"]

    assert cli.main(["infra", "--task", "vniah", "--mode", "sample", "--rebuilder", "scr:K=6,r=0", "--limit", "1",
                     "--run-name", "g"]) == 0
    r2 = R.load_records(str(runs / "infra" / "sample" / "vniah" / "g"))[0]
    assert set(r2["edit"]) == {"full", "scr:K=6,r=0"}
    assert r2["edit"]["full"]["kl_ref"] == 0 and r2["selection"] == r["selection"]   # same frozen v0 edit
    if r2["edit_changed"]:
        assert r2["edit"]["scr:K=6,r=0"]["stats"]["computed_tokens"] < r2["edit"]["full"]["stats"]["computed_tokens"]

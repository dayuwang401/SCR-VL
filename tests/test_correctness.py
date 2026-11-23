"""§4 correctness tests. Run: source env.sh && CUDA_VISIBLE_DEVICES=0 $PY -m pytest -q tests"""
import json
import os
import sys

import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vctx.policy import apply_edit, delete_segments, oracle_selection  # noqa: E402
from vctx.kvops import cache_layers  # noqa: E402
from vctx.positions import uniform_delta  # noqa: E402
from vctx.runtime import make_engine, ANSWER_PROMPT, ROOT, build_blocks, load_banks, load_model  # noqa: E402
from vctx.segments import make_segments  # noqa: E402
from vctx.tasks.vniah import make_samples  # noqa: E402

_SUFFIX = "".join("_" + v for v in (os.environ.get("VCTX_FAMILY", ""), os.environ.get("VCTX_ATTN", "")) if v and v != "sdpa")
NUMBERS = os.path.join(ROOT, f"results/test_numbers{_SUFFIX}{os.environ.get('VCTX_TEST_SUFFIX', '')}.json")
N_SEG, N_FR = 12, 4


def record(key, value):
    d = json.load(open(NUMBERS)) if os.path.exists(NUMBERS) else {}
    d[key] = value
    os.makedirs(os.path.dirname(NUMBERS), exist_ok=True)
    json.dump(d, open(NUMBERS, "w"), indent=1)


@pytest.fixture(scope="module")
def ctx():
    torch.manual_seed(0)
    banks, sizes, durs = load_banks()
    model, proc = load_model("cuda:0")
    eng = make_engine(model, proc, banks, sizes)
    s = make_samples(durs, 1, seed=123)[1]
    segs = make_segments(s["film"], s["win_start"], s["duration"], N_SEG, N_FR, s["needle"])
    old_blocks = build_blocks(eng, segs, s)
    st0, _, _ = eng.run_full(old_blocks, store_vit=True)
    sel = oracle_selection(segs) or [N_SEG // 2]
    if sel[0] == 1:
        sel = [2]
    edited = apply_edit(segs, sel, dense_frames=16)
    new_blocks = build_blocks(eng, edited, s) + [eng.text_block(ANSWER_PROMPT)]
    return dict(eng=eng, s=s, segs=segs, st0=st0, old_blocks=old_blocks, new_blocks=new_blocks)


def dist(a, b):
    la, lb = F.log_softmax(a, -1), F.log_softmax(b, -1)
    return {"kl": float((la.exp() * (la - lb)).sum()), "top1_same": int(a.argmax()) == int(b.argmax()),
            "max_abs_logit": float((a - b).abs().max())}


def test_position_consistency(ctx):
    eng = ctx["eng"]
    n_checked = 0
    for blocks in (ctx["old_blocks"], ctx["new_blocks"]):
        _, sl, pos = eng.layout(blocks)
        for b, (a, e) in zip(blocks, sl):
            if b.kind != "seg":
                continue
            local = eng.layout([b])[2]  # segment alone, starting at 0
            d = pos[:, a:e] - local
            assert bool((d == d[0, 0]).all()), "segment positions are not a pure shift of its local positions"
            n_checked += 1
    # every survivor of the edit moves by one Δ shared by t, h, w
    _, osl, opos = eng.layout(ctx["old_blocks"])
    _, nsl, npos = eng.layout(ctx["new_blocks"])
    omap = {b.key: i for i, b in enumerate(ctx["old_blocks"])}
    deltas = []
    for i, b in enumerate(ctx["new_blocks"]):
        if b.kind == "seg" and b.key in omap:
            d = uniform_delta(opos, osl[omap[b.key]], npos, nsl[i])
            assert d is not None
            deltas.append(d)
    assert any(d != 0 for d in deltas)
    record("position_consistency", {"segments_checked": n_checked, "survivor_deltas": deltas})


def test_layer0_exact(ctx):
    eng = ctx["eng"]
    stf, _, _ = eng.run_full(ctx["new_blocks"])
    sts, _, ss = eng.run_scr(ctx["st0"], ctx["new_blocks"], K=100, r=0)
    assert ss["n_reloc"] > 0 and ss["delta_fail"] == 0
    omap = {b.key: i for i, b in enumerate(ctx["old_blocks"])}
    j = eng.common_prefix(ctx["old_blocks"], ctx["new_blocks"])
    errs, rel, unshifted = [], [], []
    for i, b in enumerate(ctx["new_blocks"]):
        if i < j or b.kind != "seg" or b.key not in omap:
            continue
        a, e = stf.slices[i]
        kf = cache_layers(stf.cache)[0][0][:, :, a:e].float()
        ks = cache_layers(sts.cache)[0][0][:, :, a:e].float()
        oa, oe = ctx["st0"].slices[omap[b.key]]
        ko = cache_layers(ctx["st0"].cache)[0][0][:, :, oa:oe].float()
        errs.append(float((kf - ks).abs().max()))
        rel.append(float((kf - ks).norm() / kf.norm()))
        unshifted.append(float((kf - ko).norm() / kf.norm()))
        # values are position-free and must match exactly at layer 0
        assert torch.equal(cache_layers(stf.cache)[1][0][:, :, a:e], cache_layers(sts.cache)[1][0][:, :, a:e])
    record("layer0_key", {"n_segments": len(errs), "max_abs_err": max(errs), "max_rel_err": max(rel),
                          "rel_err_without_shift_min": min(unshifted),
                          "max_abs_key": float(cache_layers(stf.cache)[0][0].abs().max())})
    assert max(rel) < 1e-2 and min(unshifted) > 10 * max(rel)


def test_no_edit_equivalence(ctx):
    eng = ctx["eng"]
    blocks = ctx["old_blocks"] + [eng.text_block(ANSWER_PROMPT)]
    _, lf, _ = eng.run_full(blocks)
    _, ls, ss = eng.run_scr(ctx["st0"], blocks, K=6)
    assert ss["n_reloc"] == 0 and ss["computed_tokens"] == len(blocks[-1].ids)
    d = dist(ls, lf)
    record("no_edit_scr_vs_full", d)
    assert d["top1_same"] and d["kl"] < 1e-2


def test_prefix_exact(ctx):
    eng = ctx["eng"]
    _, lf, _ = eng.run_full(ctx["new_blocks"])
    _, lp, sp = eng.run_prefix(ctx["st0"], ctx["new_blocks"])
    assert sp["reused_prefix_tokens"] > 0
    d = dist(lp, lf)
    record("prefix_vs_full", d)
    assert d["top1_same"] and d["kl"] < 1e-2


def test_delete_tail_scr_equals_prefix(ctx):
    eng, s, segs = ctx["eng"], ctx["s"], ctx["segs"]
    blocks = build_blocks(eng, delete_segments(segs, [segs[-1].seg_id]), s) + [eng.text_block(ANSWER_PROMPT)]
    _, lp, _ = eng.run_prefix(ctx["st0"], blocks)
    _, ls, ss = eng.run_scr(ctx["st0"], blocks, K=6)
    assert ss["n_reloc"] == 0 and ss["relocated_tokens"] == 0
    record("delete_tail_scr_vs_prefix", {"max_abs_logit": float((lp - ls).abs().max())})
    assert torch.equal(lp, ls)

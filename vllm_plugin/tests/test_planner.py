"""CPU planner tests. Mirrors the invariants in vctx/engine.py:run_scr + tests/test_correctness.py."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import torch
from scr_vl_vllm.planner import Block, make_plan, layout_slices


def mk(n_seg=4, seg_len=10, head=5, tail=5):
    """head | seg1..segN | tail"""
    blocks = [Block("head", head, "text")]
    blocks += [Block(f"s{i}", seg_len, "seg") for i in range(n_seg)]
    blocks.append(Block("tail", tail, "text"))
    return blocks


def test_no_edit_is_pure_prefix():
    old = mk()
    plan = make_plan(old, old, K=6)
    assert plan.prefix_tokens == sum(b.n_tokens for b in old), plan.prefix_tokens
    assert plan.relocations == [], plan.relocations
    assert plan.prefill_spans(sum(b.n_tokens for b in old)) == []
    print("  no-edit -> full prefix hit, nothing to prefill  OK")


def test_delete_middle_shifts_suffix():
    """Delete s0: s1..s3 move left by seg_len. That is the textbook SCR case."""
    old = mk()
    new = [b for b in old if b.key != "s0"]
    plan = make_plan(old, new, K=6)
    total = sum(b.n_tokens for b in new)
    # prefix hit = head only (s1 differs, so the common prefix stops at head)
    assert plan.prefix_tokens == 5, plan.prefix_tokens
    moved = {r.key: r for r in plan.relocations}
    assert set(moved) == {"s1", "s2", "s3"}, moved.keys()
    for k in moved:
        assert moved[k].delta == -10, (k, moved[k].delta)
    assert plan.relocated_tokens() == 30
    spans = plan.prefill_spans(total)
    print(f"  delete s0 -> relocated {len(moved)} segs by -10, prefill spans {spans}")
    # deleting the FIRST segment leaves no gap: everything slides, and only the
    # trailing text block (not a seg, so never relocated) needs a forward pass
    assert spans == [(35, 40)], spans


def test_K_limit_and_order():
    old = mk(n_seg=8)
    new = [b for b in old if b.key not in ("s0", "s1")]
    p3 = make_plan(old, new, K=3)
    p8 = make_plan(old, new, K=8)
    assert len(p3.relocations) == 3, len(p3.relocations)
    assert len(p8.relocations) == 6, len(p8.relocations)
    assert p3.relocated_tokens() < p8.relocated_tokens()
    print(f"  K=3 copies {p3.relocated_tokens()} tok, K=8 copies {p8.relocated_tokens()} tok  OK")


def test_protect_excludes_nearest():
    old = mk(n_seg=6)
    new = [b for b in old if b.key != "s0"]
    p0 = make_plan(old, new, K=99, protect=0)
    p2 = make_plan(old, new, K=99, protect=2)
    assert len(p2.relocations) == len(p0.relocations) - 2, (len(p0.relocations), len(p2.relocations))
    print(f"  protect=2 drops the 2 segments nearest the question  OK")


def test_uniform_delta_rejects_nonuniform():
    """A block whose internal positions changed (e.g. frames-per-segment edited) must be
    recomputed, not moved. Position arrays make that detectable."""
    old = mk(n_seg=3, seg_len=10)
    new = mk(n_seg=3, seg_len=10)
    new = [b for b in new if b.key != "s0"]
    # build index-based positions for both layouts, then corrupt one block's span
    def pos_of(blocks, per_token=None):
        n = sum(b.n_tokens for b in blocks)
        p = torch.arange(n)
        return p.view(1, -1).expand(3, -1).clone()

    po = pos_of(old)
    pn = pos_of(new)
    ok = make_plan(old, new, po, pn, K=99)
    assert ok.delta_fail == 0 and len(ok.relocations) == 2

    # corrupt: stretch s3's tokens so its internal offsets no longer match
    sl = layout_slices(new)[[b.key for b in new].index("s2")]
    pn[:, sl[0]:sl[1]] += torch.arange(sl[1] - sl[0])
    bad = make_plan(old, new, po, pn, K=99)
    assert bad.delta_fail >= 1, bad.describe()
    assert all(r.key != "s2" for r in bad.relocations), bad.relocations
    print(f"  non-uniform positions -> delta_fail={bad.delta_fail}, s2 recomputed  OK")


def test_prefill_spans_cover_everything():
    """The union of prefill spans + relocated ranges + prefix must be the whole sequence,
    with no overlap. This is the accounting invariant the connector relies on."""
    old = mk(n_seg=6, seg_len=7, head=3, tail=4)
    new = [b for b in old if b.key not in ("s1", "s3")]
    plan = make_plan(old, new, K=4)
    total = sum(b.n_tokens for b in new)
    covered = [(0, plan.prefix_tokens)] + plan.relocated_ranges() + plan.prefill_spans(total)
    covered.sort()
    pos = 0
    for lo, hi in covered:
        assert lo == pos, (lo, pos, covered)
        pos = hi
    assert pos == total, (pos, total)
    print(f"  coverage exact: prefix + {len(plan.relocations)} reloc + "
          f"{len(plan.prefill_spans(total))} prefill spans == {total}  OK")


def test_no_relocation_when_keys_all_new():
    old = mk(n_seg=3)
    new = [Block(f"x{i}", 10, "seg") for i in range(3)]
    plan = make_plan(old, new, K=9)
    assert plan.relocations == []
    assert plan.prefix_tokens == 0
    print("  all-new segments -> no relocation, full prefill  OK")




def test_blocks_from_spans_roundtrip():
    """Segment spans recorded once must map two prompts (before/after an edit) onto the
    same content keys for every surviving segment."""
    from scr_vl_vllm.planner import blocks_from_spans

    # 5 text | seg A (4 tok) | 3 text | seg B (4 tok) | 2 text
    ids = list(range(5)) + [100] * 4 + list(range(5, 8)) + [200] * 4 + list(range(8, 10))
    spans = [(5, 9, "A"), (12, 16, "B")]
    blocks = blocks_from_spans(ids, spans)
    assert [b.kind for b in blocks] == ["text", "seg", "text", "seg", "text"], blocks
    assert [b.n_tokens for b in blocks] == [5, 4, 3, 4, 2], blocks
    assert blocks[1].key == "A" and blocks[3].key == "B"

    # after deleting seg A the same segments must still key-match
    new_ids = ids[:5] + ids[9:]
    new_spans = [(5, 9, "B")]
    nb = blocks_from_spans(new_ids, new_spans)
    assert any(b.key == "B" and b.kind == "seg" for b in nb), nb
    assert all(b.key != "A" for b in nb)
    print(f"  spans->blocks: {[b.kind for b in blocks]} -> {[b.kind for b in nb]}  OK")


def test_unchanged_question_still_matches():
    """The trailing question text is a text block; identical text must hash identically,
    so the common prefix extends past the segments instead of stopping early."""
    from scr_vl_vllm.planner import blocks_from_spans
    ids = [1] * 3 + [9] * 4 + [7] * 3
    spans = [(3, 7, "A")]
    b = blocks_from_spans(ids, spans)
    b2 = blocks_from_spans(ids, spans)
    assert [x.key for x in b] == [x.key for x in b2]
    plan = make_plan(b, b2, K=6)
    assert plan.prefix_tokens == len(ids)
    print("  identical prompt -> identical keys -> full prefix  OK")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            print(name)
            fn()
    print("\nALL PASS")

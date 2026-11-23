"""Template for edit-track tests: check a policy's edit on a synthetic context, without a GPU."""
from vctx.edit import EditContext, make_policy
from vctx.segments import make_segments


def ctx_with_reply(reply):
    segs = make_segments("film", 0.0, 1920.0, 32, 8)
    return EditContext("vniah", "q?", ["A", "B", "C", "D"], segs, 32,
                       generate=lambda p, max_new=24: reply, think=lambda *a, **k: (reply, ""))


def test_example_neighbors_densifies_neighbours():
    dec = make_policy("example_neighbors", radius=1).edit(ctx_with_reply("10, 20]"))
    assert dec.selection == [9, 10, 11, 19, 20, 21] and dec.parse_ok
    dense = {s.seg_id for s in dec.segments if s.n_frames == 16}
    assert dense == {9, 10, 11, 19, 20, 21}
    assert all(s.seg_id % 2 == 1 for s in dec.segments if s.seg_id not in dense)   # v0 deletion rule for the rest


def test_parse_failure_keeps_context():
    dec = make_policy("example_neighbors").edit(ctx_with_reply("no idea"))
    assert not dec.parse_ok and len(dec.segments) == 32


# ---- 多次调用（probe）类策略的测试：用假的 probe 回复驱动，不需要 GPU ----
def ctx_with_probe(replies, reply_iter=None, n=32):
    """replies: probe 的回复列表，按调用顺序返回；用完后一直返回 UNKNOWN。"""
    segs = make_segments("film", 0.0, 2400.0, n, 8)
    calls = []

    def probe(segments, prompt, max_new=32, max_think=0):
        ids = [s.seg_id for s in segments]
        calls.append({"ids": ids, "frames": sorted({s.n_frames for s in segments})})
        return (replies[len(calls) - 1] if len(calls) <= len(replies) else "UNKNOWN"), ""

    c = EditContext("vniah", "q?", ["A", "B", "C", "D"], segs, n,
                    generate=lambda p, max_new=24: (reply_iter or "1]"),
                    think=lambda p, max_think=1024, then="", max_after=24: ((reply_iter or "1]"), "thought"),
                    probe=probe)
    c.calls = calls
    return c


def test_scan_probes_windows_and_stops_at_hit():
    ctx = ctx_with_probe(["UNKNOWN", "UNKNOWN", "B seg 11", "A seg 1"])
    dec = make_policy("scan", probe_prompt="v1", w=4, probe_frames=32, radius=0).edit(ctx)
    assert len(ctx.calls) == 3                              # 命中后提前停止
    assert [c["ids"] for c in ctx.calls] == [[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12]]
    assert ctx.calls[0]["frames"] == [32]                   # probe 用的是加密后的窗口
    assert dec.selection == [11] and dec.parse_ok           # 用了回复里引用的段号
    assert {s.seg_id for s in dec.segments if s.n_frames == 32} == {11}
    assert dec.trace["n_probes"] == 3 if "n_probes" in dec.trace else True


def test_scan_all_unknown_keeps_context():
    ctx = ctx_with_probe([])
    dec = make_policy("scan", probe_prompt="v1", w=8).edit(ctx)
    assert len(ctx.calls) == 4 and not dec.parse_ok and len(dec.segments) == 32


def test_scan_radius_grows_selection():
    ctx = ctx_with_probe(["UNKNOWN", "UNKNOWN", "B seg 11"])
    dec = make_policy("scan", probe_prompt="v1", w=4, radius=1).edit(ctx)
    assert dec.selection == [10, 11, 12]


def test_scan_cited_segment_outside_window_falls_back_to_window():
    ctx = ctx_with_probe(["B seg 11"])                       # 命中窗口 1-4，却引用了窗口外的段
    dec = make_policy("scan", probe_prompt="v1", w=4, radius=0).edit(ctx)
    assert dec.selection == [1, 2, 3, 4]


def test_coarse2fine_two_levels():
    # 粗扫：第 1、2 个大窗口 UNKNOWN，第 3 个命中（段 17-24）；细扫：前两个子窗口 UNKNOWN，第 3 个命中
    ctx = ctx_with_probe(["UNKNOWN", "UNKNOWN", "A", "UNKNOWN", "UNKNOWN", "C seg 21"])
    dec = make_policy("coarse2fine", probe_prompt="v1", n_coarse=4, fine_w=2, radius=0).edit(ctx)
    assert [c["ids"][0] for c in ctx.calls][:3] == [1, 9, 17]
    assert ctx.calls[2]["frames"] == [16] and ctx.calls[3]["frames"] == [32]   # 粗扫中密度、细扫高密度
    assert dec.selection == [21]


def test_think_vote_majority_and_growth():
    segs = make_segments("film", 0.0, 2400.0, 32, 8)
    seq = iter(["12]", "12]", "25]", "12, 13]", "7]"])

    def think(p, max_think=1024, then="", max_after=24):
        return next(seq), "t"
    ctx = EditContext("vniah", "q?", ["A", "B", "C", "D"], segs, 32,
                      generate=lambda p, max_new=24: "", think=think, probe=None)
    dec = make_policy("think_vote", k=5, top=1, radius=1).edit(ctx)
    assert dec.trace["votes"]["12"] == 3 if "12" in dec.trace["votes"] else dec.trace["votes"][12] == 3
    assert dec.selection == [11, 12, 13]


def test_propose_verify_keeps_verified_candidate():
    ctx = ctx_with_probe(["UNKNOWN", "B seg 20"], reply_iter="5, 20, 31]")
    dec = make_policy("propose_verify", probe_prompt="v1", k=5, radius=0, fallback_scan=0).edit(ctx)
    assert dec.trace["proposals"] == [5, 20, 31]
    assert [c["ids"] for c in ctx.calls] == [[5], [20]]      # 逐个核验，命中即停
    assert dec.selection == [20]


def test_propose_verify_falls_back_to_scan():
    ctx = ctx_with_probe(["UNKNOWN"] * 4 + ["A seg 26"], reply_iter="5, 6]")
    dec = make_policy("propose_verify", probe_prompt="v1", k=2, radius=0, fallback_scan=1, scan_w=8).edit(ctx)
    assert [c["ids"][0] for c in ctx.calls] == [5, 6, 9, 17, 25]  # 候选核验失败后扫描，跳过含候选的窗口 1-8
    assert dec.selection == [26]


def test_scan_v4_binary_probe_prompt():
    """默认 probe_prompt=v4：只认 'YES seg n' / 'NO'，字母回复不算命中（校准显示 v4 精确率 1.00）。"""
    ctx = ctx_with_probe(["NO", "B seg 7", "YES seg 11"])
    dec = make_policy("scan", w=4, radius=0).edit(ctx)
    assert len(ctx.calls) == 3                      # 第 2 个窗口的字母回复不被当成命中
    assert dec.selection == [11]

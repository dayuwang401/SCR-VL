"""coarse2fine: 两级搜索，先粗扫再细看，probe 次数比 scan 少。

第 1 级：把 32 段分成 n_coarse 个大窗口，每个窗口整体中等加密后 probe 一次，挑出回答了的窗口。
第 2 级：在该窗口内再分成宽度 fine_w 的小窗口，逐个高密度 probe，定位到具体段。
找不到就退回第 1 级里"最像"的窗口（第一个非 UNKNOWN，或全 UNKNOWN 时不编辑）。
"""
from .. import EditDecision, register
from ..common import PROBES, probe_said_yes, cited_segments, densify, grow, keep_only, prompt


@register
class Coarse2Fine:
    name = "coarse2fine"

    def __init__(self, probe_prompt="v4", n_coarse=4, coarse_frames=16, fine_w=2, fine_frames=32, dense_frames=32, radius=1):
        self.pv = probe_prompt
        self.nc, self.cf, self.fw = int(n_coarse), int(coarse_frames), int(fine_w)
        self.ff, self.df, self.radius = int(fine_frames), int(dense_frames), int(radius)

    def edit(self, ctx):
        n = ctx.n_segments
        step = max(1, n // self.nc)
        coarse = [list(range(i + 1, min(i + step, n) + 1)) for i in range(0, n, step)]
        trace = {"coarse": [], "fine": []}
        chosen = None
        for win in coarse:
            txt, _ = ctx.probe(keep_only(ctx.segments, win, self.cf), prompt(PROBES[self.pv]), max_new=24)
            trace["coarse"].append([win[0], win[-1], (txt or "").strip()[:60]])
            if probe_said_yes(self.pv, txt):
                chosen = win
                break
        if chosen is None:
            return EditDecision(ctx.segments, [], False, trace)
        hits = []
        for i in range(0, len(chosen), self.fw):
            sub = chosen[i:i + self.fw]
            txt, _ = ctx.probe(keep_only(ctx.segments, sub, self.ff), prompt(PROBES[self.pv]), max_new=24)
            trace["fine"].append([sub[0], sub[-1], (txt or "").strip()[:60]])
            if probe_said_yes(self.pv, txt):
                hits += [s for s in cited_segments(txt, n) if s in sub] or sub
                break
        sel = grow(hits or chosen[:self.fw], self.radius, n)
        segs = densify([s for s in ctx.segments if s.seg_id in sel or s.seg_id % 2 == 1], sel, self.df)
        return EditDecision(segs, sel, True, trace)

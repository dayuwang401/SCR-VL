"""scan: 不靠一次定位，而是分窗口真的再看一遍（多次 probe）。

动机：全量 V-NIAH 上，初始稀疏采样采到针时模型定位命中率 96--99%，没采到时只有 2--4%；
63% 的题属于后者。信息根本不在上下文里，再怎么改 prompt 也无用，必须主动"加密后重看"。

流程：把 32 段切成若干宽度为 w 的窗口；每个窗口单独构造一个临时上下文（只留该窗口、加密到 dense 帧），
问一个与任务无关的问题："这些片段够回答问题吗？够就给选项字母+证据段号，不够就回 UNKNOWN"。
收集回答了的窗口，最终编辑 = 把这些窗口（或其引用的段）加密保留。
"""
from .. import EditDecision, register
from ..common import PROBES, probe_said_yes, cited_segments, densify, grow, keep_only, prompt, windows


@register
class Scan:
    name = "scan"

    def __init__(self, probe_prompt="v4", w=4, probe_frames=32, dense_frames=32, radius=0, max_keep=8, think=0, early_stop=1):
        self.pv = probe_prompt
        self.w, self.pf, self.df = int(w), int(probe_frames), int(dense_frames)
        self.radius, self.max_keep, self.think, self.early = int(radius), int(max_keep), int(think), int(early_stop)

    def edit(self, ctx):
        hits, replies = [], []
        for win in windows(ctx.n_segments, self.w):
            txt, _ = ctx.probe(keep_only(ctx.segments, win, self.pf), prompt(PROBES[self.pv]), max_new=24, max_think=self.think)
            replies.append([win[0], win[-1], (txt or "").strip()[:60]])
            if probe_said_yes(self.pv, txt):
                cited = [s for s in cited_segments(txt, ctx.n_segments) if s in win]
                hits += cited or win
                if self.early:
                    break
        trace = {"probe_replies": replies}
        if not hits:
            return EditDecision(ctx.segments, [], False, trace)
        sel = grow(hits, self.radius, ctx.n_segments)[:self.max_keep]
        # 最终上下文：选中段加密，其余段保留低帧率（给模型时间上下文），与 v0 的"删偶数段"保持同一风格
        segs = densify([s for s in ctx.segments if s.seg_id in sel or s.seg_id % 2 == 1], sel, self.df)
        return EditDecision(segs, sel, True, trace)

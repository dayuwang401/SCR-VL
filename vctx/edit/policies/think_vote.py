"""think_vote: 自洽性投票 + 邻域扩张。不加 probe，只多次用模型的思考能力。

v0_think 只采样一次推理；这里独立采样 k 次（每次不同随机种子），对段号投票，票数最高的若干段再向两侧扩张
radius 段。动机：全量数据里有相当比例的失败是"看到了针但段号差一位"。
"""
import collections

from ... import policy as _rule
from .. import EditDecision, register
from ..common import densify, grow
from .v0_think import LOC_THINK


@register
class ThinkVote:
    name = "think_vote"

    def __init__(self, k=5, radius=1, dense_frames=32, max_think=512, top=2):
        self.k, self.radius, self.df = int(k), int(radius), int(dense_frames)
        self.max_think, self.top = int(max_think), int(top)

    def edit(self, ctx):
        votes, raws = collections.Counter(), []
        for _ in range(self.k):
            raw, _th = ctx.think(LOC_THINK, max_think=self.max_think, then="[", max_after=24)
            raw = "[" + raw
            raws.append(raw.strip()[:40])
            for s in _rule.parse_selection(raw, ctx.n_segments) or []:
                votes[s] += 1
        trace = {"votes": dict(votes), "raw": raws}
        if not votes:
            return EditDecision(ctx.segments, [], False, trace)
        best = [s for s, _ in votes.most_common(self.top)]
        sel = grow(best, self.radius, ctx.n_segments)
        segs = densify([s for s in ctx.segments if s.seg_id in sel or s.seg_id % 2 == 1], sel, self.df)
        return EditDecision(segs, sel, True, trace)

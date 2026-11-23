"""example_neighbors: like v0, but also densify the neighbours of every selected segment."""
from ... import policy as rule
from ...runtime import LOC_PROMPT
from .. import EditDecision, register


@register
class Neighbors:
    name = "example_neighbors"

    def __init__(self, radius=1, dense_frames=16):   # 16 frames: up to 9 densified segments still fit in 32K
        self.radius, self.dense = int(radius), int(dense_frames)

    def edit(self, ctx):
        raw = "[" + ctx.generate(LOC_PROMPT + "[", max_new=24)
        sel = rule.parse_selection(raw, ctx.n_segments)
        if not sel:
            return EditDecision(ctx.segments, [], False, {"loc_output": raw})
        grown = sorted({j for i in sel for j in range(i - self.radius, i + self.radius + 1)
                        if 1 <= j <= ctx.n_segments})
        segs = rule.apply_edit(ctx.segments, grown, self.dense)   # selected+neighbours densified, others: even ids dropped
        return EditDecision(segs, grown, True, {"loc_output": raw, "model_sel": sel})

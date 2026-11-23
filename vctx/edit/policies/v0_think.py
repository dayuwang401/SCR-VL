"""v0_think: same edit as v0, but the model first reasons about which segments to inspect (thinking models)."""
from ... import policy as _rule
from .. import EditDecision, register

LOC_THINK = ("Think about which parts of the video you need to inspect more closely to answer the question: those "
             "segments will be re-sampled at a higher frame rate and some other segments will be removed. Then reply "
             "only with a JSON list of at most 3 segment numbers.<|im_end|>\n<|im_start|>assistant\n<think>\n")


@register
class V0Think:
    name = "v0_think"

    def __init__(self, dense_frames=_rule.DENSE_FRAMES, max_think=1024):
        self.dense_frames, self.max_think = int(dense_frames), int(max_think)

    def edit(self, ctx):
        raw, thought = ctx.think(LOC_THINK, max_think=self.max_think, then="[", max_after=24)
        raw = "[" + raw
        sel = _rule.parse_selection(raw, ctx.n_segments)
        segs = _rule.apply_edit(ctx.segments, sel, self.dense_frames) if sel else ctx.segments
        return EditDecision(segs, sel or [], sel is not None, {"loc_output": raw, "loc_thought": thought})

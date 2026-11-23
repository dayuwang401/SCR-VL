"""v0: the rule used in the paper (frozen for the infra track).
Localize with a JSON-list prompt pre-filled with "[", densify <=3 selected segments to 32 frames, delete unselected
segments with an even id. Parse failure -> no edit."""
from ... import policy as _rule
from ...runtime import LOC_PROMPT
from .. import EditDecision, register


@register
class V0:
    name = "v0"

    def __init__(self, dense_frames=_rule.DENSE_FRAMES, max_new=24):
        self.dense_frames, self.max_new = int(dense_frames), int(max_new)

    def edit(self, ctx):
        raw = "[" + ctx.generate(LOC_PROMPT + "[", max_new=self.max_new)
        sel = _rule.parse_selection(raw, ctx.n_segments)
        segs = _rule.apply_edit(ctx.segments, sel, self.dense_frames) if sel else ctx.segments
        return EditDecision(segs, sel or [], sel is not None, {"loc_prompt": LOC_PROMPT + "[", "loc_output": raw})

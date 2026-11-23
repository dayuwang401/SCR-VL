"""propose_verify: 先让模型提名候选段（带思考），再逐个加密核验，只保留核验通过的。

动机：单次定位的错误里有"自信地选错"。核验这一步把"猜"变成"看"：每个候选段单独加密后 probe 一次。
全部核验失败时，可选退回扫描（fallback_scan=1）——这相当于 think 先给先验、scan 再兜底。
"""
from ... import policy as _rule
from .. import EditDecision, register
from ..common import PROBES, probe_said_yes, cited_segments, densify, grow, keep_only, prompt, windows
from .v0_think import LOC_THINK

PROPOSE = LOC_THINK.replace("at most 3 segment numbers", "at most {k} segment numbers, best first")


@register
class ProposeVerify:
    name = "propose_verify"

    def __init__(self, probe_prompt="v4", k=5, verify_frames=32, dense_frames=32, radius=1, max_think=512, fallback_scan=1, scan_w=4):
        self.pv = probe_prompt
        self.k, self.vf, self.df = int(k), int(verify_frames), int(dense_frames)
        self.radius, self.max_think = int(radius), int(max_think)
        self.fallback_scan, self.scan_w = int(fallback_scan), int(scan_w)

    def edit(self, ctx):
        raw, thought = ctx.think(PROPOSE.format(k=self.k), max_think=self.max_think, then="[", max_after=32)
        raw = "[" + raw
        cands = _rule.parse_selection(raw, ctx.n_segments) or []
        trace = {"proposals": cands, "raw": raw.strip()[:60], "verify": []}
        ok = []
        for c in cands[:self.k]:
            txt, _ = ctx.probe(keep_only(ctx.segments, grow([c], self.radius, ctx.n_segments), self.vf),
                               prompt(PROBES[self.pv]), max_new=24)
            good = probe_said_yes(self.pv, txt)
            trace["verify"].append([c, good, (txt or "").strip()[:40]])
            if good:
                ok.append(c)
                break
        if not ok and self.fallback_scan:
            trace["scan"] = []
            for win in windows(ctx.n_segments, self.scan_w):
                if set(win) & set(cands):
                    continue
                txt, _ = ctx.probe(keep_only(ctx.segments, win, self.vf), prompt(PROBES[self.pv]), max_new=24)
                trace["scan"].append([win[0], win[-1], (txt or "").strip()[:40]])
                if probe_said_yes(self.pv, txt):
                    ok = [s for s in cited_segments(txt, ctx.n_segments) if s in win] or win
                    break
        sel = grow(ok or cands[:1], self.radius, ctx.n_segments)
        if not sel:
            return EditDecision(ctx.segments, [], False, trace)
        segs = densify([s for s in ctx.segments if s.seg_id in sel or s.seg_id % 2 == 1], sel, self.df)
        return EditDecision(segs, sel, bool(ok or cands), trace)

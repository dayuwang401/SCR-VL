"""Infra-track candidates beyond the paper's SCR-VL. Each one is a hypothesis about where the approximation hurts.

Rank them with the answer-free harness, never with task accuracy:
    python -m vctx.cli trace --task vniah --mode sample --pattern v0
    python -m vctx.cli infra-eval --task vniah --mode sample --pattern v0 --rebuilder scr_early:K=6 --rebuilder prefix
"""
from . import register


def _scr(engine, old, blocks, **kw):
    return engine.run_scr(old, blocks, **kw)


@register("scr_early")
def scr_early(engine, old, blocks, K=6, r=0, repair="head"):
    """Prefer the survivors that sit earliest in the new sequence. Hypothesis: a segment's copied KV is wrong only
    because the context *before* it changed, and less of it has changed for early segments."""
    return _scr(engine, old, blocks, K=K, r=r, order="early", repair=repair)


@register("scr_late")
def scr_late(engine, old, blocks, K=6, r=0, repair="head"):
    """Control for scr_early: prefer the latest survivors."""
    return _scr(engine, old, blocks, K=K, r=r, order="late", repair=repair)


@register("scr_small")
def scr_small(engine, old, blocks, K=6, r=0, repair="head"):
    """Control for the default size ordering: relocate the smallest survivors first (least compute saved per segment)."""
    return _scr(engine, old, blocks, K=K, r=r, order="small", repair=repair)


@register("scr_all")
def scr_all(engine, old, blocks, r=0, order="size", repair="head"):
    """No budget: relocate every survivor. Upper bound on the compute saving, and on the approximation error."""
    return _scr(engine, old, blocks, K=10 ** 9, r=r, order=order, repair=repair)


@register("scr_tailrepair")
def scr_tailrepair(engine, old, blocks, K=6, r=16, order="size"):
    """Recompute the LAST r tokens of each relocated block instead of the first r: those are the tokens the following
    blocks attend to most closely."""
    return _scr(engine, old, blocks, K=K, r=r, order=order, repair="tail")


@register("scr_visrepair")
def scr_visrepair(engine, old, blocks, K=6, r=16, order="size"):
    """Recompute up to the r-th visual token of each relocated block. The r-on-the-label variant did nothing, which
    suggested the error lives in the visual tokens rather than in the timestamp text."""
    return _scr(engine, old, blocks, K=K, r=r, order=order, repair="vis")


@register("scr_vistail")
def scr_vistail(engine, old, blocks, K=6, r=16, order="size"):
    """Recompute the LAST r visual tokens of each relocated block: tail repair, but skipping the timestamp text."""
    return _scr(engine, old, blocks, K=K, r=r, order=order, repair="vistail")


@register("scr_protect")
def scr_protect(engine, old, blocks, K=10 ** 9, r=0, protect=2, order="size", repair="head"):
    """Never relocate the last `protect` survivors. The question sits at the end of the context and attends most
    strongly to what is near it, so those segments are recomputed with the correct left context."""
    return _scr(engine, old, blocks, K=K, r=r, order=order, repair=repair, protect=protect)

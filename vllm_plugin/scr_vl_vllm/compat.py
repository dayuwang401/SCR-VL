"""Version guard and the scheduling seam.

SCR needs one thing from vLLM's scheduling loop that has no public API: a per-request
upper bound on the prefill tokens scheduled in a step, so a chunk can stop exactly where
a relocated span begins. vLLM happens to call `Scheduler._mamba_block_aligned_split`
once per branch, right before `allocate_slots`, for every model if the scheduler sets
`need_mamba_block_aligned_split`. We use that as the seam.

This is a seam, not a fork: no vLLM source is modified. But it is also not a public
interface, so we verify it at import time against the installed source and fail loudly
rather than silently serving without the cap.
"""
from __future__ import annotations

import inspect

# Verified identical in shape on 0.33.0 and 0.34.0.
SUPPORTED = ("0.33.0", "0.34.0")

SEAM = "_mamba_block_aligned_split"
SEAM_PARAMS = ["self", "request", "num_new_tokens",
               "num_new_local_computed_tokens", "num_external_computed_tokens"]


def check(vllm_version: str | None = None, allow_untested: bool = False) -> dict:
    """Return a report dict; raise if the seam is not where we expect it."""
    import vllm
    from vllm.v1.core.sched.scheduler import Scheduler

    ver = vllm_version or getattr(vllm, "__version__", "unknown")
    report = {"version": ver, "calls": 0, "gates": 0, "params": [], "ok": False}

    src = inspect.getsource(Scheduler.schedule)
    report["calls"] = src.count(f"self.{SEAM}(")
    report["gates"] = src.count("if self.need_mamba_block_aligned_split:")
    report["params"] = [p for p in inspect.signature(
        getattr(Scheduler, SEAM)).parameters]
    report["ok"] = (report["calls"] == 2 and report["gates"] == 2
                    and report["params"] == SEAM_PARAMS)

    if not report["ok"]:
        msg = (f"scr_vl_vllm: the scheduler seam moved (version={ver}, "
               f"calls={report['calls']}, gates={report['gates']}, "
               f"params={report['params']}); SCR's prefill cap would not be applied.")
        if not allow_untested:
            raise RuntimeError(msg + " Set SCRVL_ALLOW_UNTESTED_VLLM=1 to try anyway.")
        import sys
        print("[scr] WARNING " + msg, file=sys.stderr, flush=True)
    elif ver not in SUPPORTED and not allow_untested:
        raise RuntimeError(
            f"scr_vl_vllm: vLLM {ver} is not in the tested set {SUPPORTED}, although the seam "
            f"looks intact. Set SCRVL_ALLOW_UNTESTED_VLLM=1 to proceed.")
    return report

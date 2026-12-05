"""SCR-VL settings. Everything is an environment variable so the same image serves both."""
import os

_TRUE = {"1", "true", "yes", "on"}


def flag(name: str, default: bool = False) -> bool:
    return os.environ.get(name, "1" if default else "0").lower() in _TRUE


def integer(name: str, default: int) -> int:
    return int(os.environ.get(name, default))


def number(name: str, default: float) -> float:
    return float(os.environ.get(name, default))


def text(name: str, default: str = "") -> str:
    return os.environ.get(name, default)


ENABLED = flag("SCRVL_ENABLED", True)
K = integer("SCRVL_K", 6)                       # relocated spans per edit
ORDER = text("SCRVL_ORDER", "size")             # size | small | early | late
PROTECT = integer("SCRVL_PROTECT", 0)           # never relocate the N spans nearest the question
MIN_TOKENS = integer("SCRVL_MIN_TOKENS", 64)    # don't move spans shorter than this
MAX_SESSIONS = integer("SCRVL_MAX_SESSIONS", 32)
SIDE_TOKENS = integer("SCRVL_SIDE_TOKENS", 32768)   # a session longer than this is not pinned
BUDGET_FRAC = number("SCRVL_BUDGET_FRAC", 0.35)     # total pinned KV tokens, as a fraction of the pool
ROTATE = flag("SCRVL_ROTATE", True)             # off = ablate the rotation (must hurt)
VERIFY = flag("SCRVL_VERIFY", False)            # recompute and diff each moved row
TRACE = flag("SCRVL_TRACE", False)
ALLOW_UNTESTED = flag("SCRVL_ALLOW_UNTESTED_VLLM", False)
ALLOW_ASYNC = flag("SCRVL_ALLOW_ASYNC", False)  # experimental: async scheduling with SCR
DUMP = flag("SCRVL_DUMP", False)                # dump pinned sessions' KV to npz (fidelity eval)
DUMP_DIR = text("SCRVL_DUMP_DIR", "/tmp/scr_dump")
DUMP_TOKENS = integer("SCRVL_DUMP_TOKENS", 1024)  # max token rows dumped per session
DUMP_BATCH = integer("SCRVL_DUMP_BATCH", 4)        # dump entries drained per scheduler step

"""SCR-VL for vLLM: mid-context KV-cache reuse for video LLMs with M-RoPE."""
__version__ = "0.1.0"

from .planner import Block, Plan, Relocation, make_plan   # noqa: F401  (block-level port of run_scr)
from .mmplan import Item, MMPlan, Turn, plan_turn           # noqa: F401  (what the scheduler uses)
from .mrope import inv_freq_1d, rerotate_keys_            # noqa: F401

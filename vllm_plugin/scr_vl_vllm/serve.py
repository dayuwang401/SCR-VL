"""Launch vLLM with SCR-VL enabled (or as an ablation baseline)."""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import subprocess
import sys


def build_argv(model: str, port: int, block_size: int, enable: bool, extra: list[str]) -> list[str]:
    argv = [
        sys.executable, "-m", "vllm.entrypoints.openai.api_server",
        "--model", model,
        "--port", str(port),
        "--trust-remote-code",
        # SCR moves arbitrary token spans, so pin the fine-grained block size.
        # vLLM 0.34 changed the default to 64; 16 keeps span boundaries close.
        "--block-size", str(block_size),
        # the scheduler needs the seam for every model
        "--scheduler-cls", "scr_vl_vllm.scheduler.SCRScheduler",
        "--kv-transfer-config", json.dumps({
            "kv_connector": "SCRConnector",
            "kv_connector_module_path": "scr_vl_vllm.connector",
            "kv_role": "kv_both",
        }),
        "--no-enable-prefix-caching",   # SCR owns reuse; the prefix cache would double-count
        # Model Runner V2 is the only runner in 0.34; SCR's worker hook targets it, and the
        # custom scheduler is synchronous
        "--no-async-scheduling",
    ]
    if not enable:
        os.environ["SCRVL_ENABLED"] = "0"
    return argv + extra


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--port", type=int, default=10000)
    ap.add_argument("--block-size", type=int, default=16)
    ap.add_argument("--disable-scr", action="store_true", help="baseline: stock behaviour")
    a, rest = ap.parse_known_args()       # every other flag goes to vLLM unchanged
    argv = build_argv(a.model, a.port, a.block_size, not a.disable_scr, rest)
    print(" ".join(argv), file=sys.stderr, flush=True)
    raise SystemExit(subprocess.call(argv))


if __name__ == "__main__":
    main()

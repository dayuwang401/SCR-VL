"""Write results/env.json: versions, GPU, seed, git commit, model revision, parameter counts, data sources."""
import json
import os
import platform
import subprocess
import sys

import torch
import transformers

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vctx.runtime import MODEL_PATH, ROOT, load_banks  # noqa: E402


def sh(cmd):
    try:
        return subprocess.check_output(cmd, shell=True, cwd=ROOT, text=True).strip()
    except Exception:
        return None


def main():
    from transformers import Qwen2_5_VLForConditionalGeneration
    with torch.device("meta"):
        cfg = transformers.AutoConfig.from_pretrained(MODEL_PATH)
        m = Qwen2_5_VLForConditionalGeneration._from_config(cfg)
    n_vis = sum(p.numel() for p in m.visual.parameters())
    n_lm = sum(p.numel() for p in m.model.parameters())
    n_head = sum(p.numel() for p in m.lm_head.parameters())
    _, _, durs = load_banks()
    env = {
        "git_commit": sh("git rev-parse HEAD"),
        "model": "Qwen/Qwen2.5-VL-7B-Instruct",
        "model_revision": open(os.path.join(ROOT, "results/model_revision.txt")).read().strip(),
        "params": {"vision": n_vis, "llm_body": n_lm, "lm_head": n_head},
        "torch": torch.__version__, "cuda": torch.version.cuda, "transformers": transformers.__version__,
        "python": platform.python_version(), "gpu": torch.cuda.get_device_name(0), "n_gpu": torch.cuda.device_count(),
        "driver": sh("nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1"),
        "attn_implementation": "sdpa", "dtype": "bfloat16", "seed": 0, "films": durs,
        "cache_class": "transformers.DynamicCache (key_cache/value_cache lists of [B, kv_heads, L, head_dim])",
    }
    json.dump(env, open(os.path.join(ROOT, "results/env.json"), "w"), indent=1)
    print(json.dumps(env, indent=1))


if __name__ == "__main__":
    main()

"""Model loading, prompts and block assembly shared by tests and experiment scripts."""
import glob
import json
import os

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.environ.get("VCTX_MODEL", "Qwen/Qwen2.5-VL-7B-Instruct")
ATTN = os.environ.get("VCTX_ATTN", "sdpa")  # "sdpa" or "flash_attention_2"
N_SEGMENTS = 32

SYS = "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n"
INTRO = ("The video below is given as {n} numbered segments in temporal order. Each segment starts with its time span "
         "and shows frames sampled from that span.\n")
# Thinking models: the chat template opens "<think>\n" after the assistant tag; we close it empty so every model answers
# directly with the same prompts (VCTX_ASSIST_PREFIX="<think>\n\n</think>\n\n").
ASSIST_PREFIX = os.environ.get("VCTX_ASSIST_PREFIX", "").encode().decode("unicode_escape")
ANSWER_PROMPT = ("Answer with the option's letter from the given choices directly.<|im_end|>\n<|im_start|>assistant\n"
                 + ASSIST_PREFIX)
LOC_PROMPT = ("Which segments most likely contain the frames needed to answer the question? Reply only with a JSON "
              "list of at most 3 segment numbers, e.g. [4, 17].<|im_end|>\n<|im_start|>assistant\n" + ASSIST_PREFIX)


FAMILY = os.environ.get("VCTX_FAMILY", "qwen2.5vl")  # "qwen2.5vl" or "qwen3vl"


def load_model(device="cuda:0"):
    from transformers import AutoProcessor
    if FAMILY == "qwen3vl":
        from transformers import Qwen3VLForConditionalGeneration as M
    elif FAMILY == "qwen3vlmoe":
        from transformers import Qwen3VLMoeForConditionalGeneration as M
    else:
        from transformers import Qwen2_5_VLForConditionalGeneration as M
    model = M.from_pretrained(
        MODEL_PATH, torch_dtype=torch.bfloat16, attn_implementation=ATTN, device_map={"": device})
    model.eval()
    if FAMILY == "qwen3vlmoe":
        # HF's inference branch runs every token through all 128 experts (memory ~ tokens x experts); the per-expert
        # loop (its training branch, no dropout involved) computes only routed experts and fits 23K-token prefills.
        for m in model.modules():
            if type(m).__name__.endswith("TextExperts"):
                m.training = True
    processor = AutoProcessor.from_pretrained(MODEL_PATH)
    return model, processor


def load_banks(subdir="data/bank"):
    from .segments import FrameBank
    banks, sizes, durs = {}, {}, {}
    for p in sorted(glob.glob(os.path.join(ROOT, subdir, "*.npy"))):
        if p.endswith(".tmp.npy"):
            continue
        name = os.path.basename(p)[:-4]
        banks[name] = FrameBank(p)
        sizes[name] = banks[name].meta["size"]
        durs[name] = banks[name].meta["duration"]
    return banks, sizes, durs


def make_engine(model, processor, banks, sizes):
    if FAMILY in ("qwen3vl", "qwen3vlmoe"):
        from .engine3 import Engine3
        return Engine3(model, processor, banks, sizes)
    from .engine import Engine
    return Engine(model, processor, banks, sizes)


def question_text(sample):
    opts = "\n".join(f"{l}. {w}" for l, w in zip("ABCDE", sample["options"]))
    return f"Question: {sample['question']}\nOptions:\n{opts}\n"


def build_blocks(engine, segs, sample):
    return ([engine.text_block(SYS + INTRO.format(n=N_SEGMENTS))] + [engine.seg_block(s) for s in segs]
            + [engine.text_block(question_text(sample))])


def option_ids(tok, n=4):
    return [tok(l, add_special_tokens=False).input_ids[0] for l in "ABCDE"[:n]]


def write_jsonl(path, rec):
    with open(path, "a") as f:
        f.write(json.dumps(rec) + "\n")


def done_ids(path):
    if not os.path.exists(path):
        return set()
    out = set()
    with open(path) as f:
        for line in f:
            try:
                out.add(json.loads(line)["id"])
            except Exception:
                pass
    return out

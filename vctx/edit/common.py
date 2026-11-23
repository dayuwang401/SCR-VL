"""Helpers shared by edit policies (edit track owns this file).

A *probe* prompt must be a full user turn: text + the chat suffix. Use prompt() so thinking models also work.
"""
from dataclasses import replace

from ..runtime import ASSIST_PREFIX

SUFFIX = "<|im_end|>\n<|im_start|>assistant\n"
UNKNOWN = "UNKNOWN"
# Task-agnostic probe prompts: never mention needles or title cards, so the same policy works on Video-MME / LVB.
# 校准结果（12 题 96 个窗口，Qwen3-VL-8B-Thinking）：v1 precision 0.73 / v2 0.79 / v4 1.00，recall 均 0.92。
# 所以默认用 v4：二元检测比"顺手给个选项"更不容易乱猜。
PROBES = {
    "v1": ("Look only at the segments above. If they already contain what is needed to answer the question, reply "
           "with the letter of the correct option followed by the evidence segment number, e.g. 'B seg 14'. If the "
           f"needed moment is not visible in these segments, reply exactly {UNKNOWN}."),
    "v2": ("You are scanning a long video a few segments at a time. Most windows do NOT contain the answer. Look only "
           f"at the frames above. Reply exactly {UNKNOWN} unless you can literally see the evidence in these frames. "
           "Only if you can see it, reply with the option letter and the segment number, e.g. 'B seg 14'. Do not "
           "guess from context or plot."),
    "v4": ("Look only at the frames above. Does any frame above show the specific evidence the question asks about? "
           "Reply exactly 'YES seg <n>' naming the segment, or exactly 'NO'. Most windows show nothing relevant; "
           "answer NO unless the evidence is directly visible."),
}
PROBE = PROBES["v1"]        # 兼容旧调用


def probe_said_yes(variant, text):
    """probe 是否声称"这个窗口能回答"。v4 是 YES/NO，其余是"选项字母 or UNKNOWN"。"""
    t = (text or "").strip().lstrip("*").strip()
    if variant == "v4":
        return t.upper().startswith("YES")
    return bool(t) and UNKNOWN not in t.upper() and t[:1].upper() in "ABCDE"


def prompt(text):
    return text + SUFFIX + ASSIST_PREFIX


def densify(segs, ids, frames):
    """Re-sample the given segment ids at `frames` frames; keep everything else untouched."""
    ids = set(ids)
    return [replace(s, n_frames=frames) if s.seg_id in ids else s for s in segs]


def keep_only(segs, ids, frames=None):
    """Drop every segment except `ids` (a mid-context edit), optionally re-sampling the survivors."""
    ids = set(ids)
    return [replace(s, n_frames=frames) if frames else s for s in segs if s.seg_id in ids]


def windows(n_segments, w):
    """[[1..w], [w+1..2w], ...] over all segment ids."""
    ids = list(range(1, n_segments + 1))
    return [ids[i:i + w] for i in range(0, len(ids), w)]


def grow(ids, radius, n_segments):
    return sorted({j for i in ids for j in range(i - radius, i + radius + 1) if 1 <= j <= n_segments})


def answered(text):
    """A probe reply counts as 'found' when it is not UNKNOWN and starts with an option letter."""
    t = (text or "").strip().lstrip("*").strip()
    return bool(t) and UNKNOWN not in t.upper() and t[:1].upper() in "ABCDE"


def cited_segments(text, n_segments):
    """Segment numbers the probe cited as evidence ('B seg 14' -> [14])."""
    import re
    out = []
    for m in re.finditer(r"(?:seg(?:ment)?\.?\s*#?\s*)(\d+)", text or "", re.I):
        v = int(m.group(1))
        if 1 <= v <= n_segments and v not in out:
            out.append(v)
    return out

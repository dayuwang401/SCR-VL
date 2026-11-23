"""Edit policies: which segments to densify, and how the edited segment list is formed."""
import json
import re
from dataclasses import replace

INIT_FRAMES = 8
DENSE_FRAMES = 32
MAX_SELECT = 3


def parse_selection(text: str, n_segments: int):
    """Parse a JSON-ish list of segment numbers; None on failure."""
    m = re.search(r"\[[^\]]*\]", text)
    if not m:
        return None
    try:
        vals = json.loads(m.group(0))
    except Exception:
        vals = re.findall(r"\d+", m.group(0))
    out = []
    for v in vals:
        try:
            v = int(v)
        except Exception:
            continue
        if 1 <= v <= n_segments and v not in out:
            out.append(v)
    return out[:MAX_SELECT] or None


def oracle_selection(segs):
    return [s.seg_id for s in segs if s.overlaps_needle()][:MAX_SELECT]


def apply_edit(segs, selected, dense_frames=DENSE_FRAMES):
    """Mid-context edit: selected segments are replaced by a denser re-decode of the same time span; unselected
    segments with an even id are deleted (odd ones survive, so survivors sit between edits)."""
    sel = set(selected)
    out = []
    for s in segs:
        if s.seg_id in sel:
            out.append(replace(s, n_frames=dense_frames))
        elif s.seg_id % 2 == 1:
            out.append(s)
    return out


def delete_segments(segs, ids):
    ids = set(ids)
    return [s for s in segs if s.seg_id not in ids]

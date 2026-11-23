"""Unified task loading with two modes: "sample" (fixed subset in vctx/splits/sample_v1.json) and "full"."""
import json
import os

from ..runtime import N_SEGMENTS, ROOT, load_banks
from ..segments import make_segments

TASKS = ("vniah", "videomme", "lvb")
MODES = ("dev", "sample", "full")
SPLIT_FILES = {"sample": os.path.join(ROOT, "vctx", "splits", "sample_v1.json"),
               "dev": os.path.join(ROOT, "vctx", "splits", "dev_v1.json")}
SPLIT_FILE = SPLIT_FILES["sample"]
BANK_DIR = {"vniah": "data/bank", "videomme": "data/videomme/bank", "lvb": "data/lvb/bank"}
LONG_HW = (252, 448)  # frame size of the Video-MME / LongVideoBench banks


def load_split(mode="sample"):
    with open(SPLIT_FILES[mode if mode in SPLIT_FILES else "sample"]) as f:
        return json.load(f)


def _all_items(task, durs, banks):
    if task == "vniah":
        from ..tasks.vniah import make_samples
        return make_samples(durs, 80, seed=0)
    if task == "videomme":
        from ..tasks.longqa import load_questions
        return load_questions(ROOT, set(banks))
    from ..tasks.lvb import load_questions
    return load_questions(ROOT, set(banks))


def load_task(task, mode):
    """Returns (items, banks, sizes, durs). Items keep the full-set order; sample mode keeps only the fixed subset."""
    assert task in TASKS and mode in MODES, (task, mode)
    banks, sizes, durs = load_banks(BANK_DIR[task])
    items = _all_items(task, durs, banks)
    for i, it in enumerate(items):
        it["idx"] = i
    if mode != "full":
        keep = set(load_split(mode)[task])
        items = [it for it in items if it["id"] in keep]
        missing = keep - {it["id"] for it in items}
        if missing:
            raise RuntimeError(f"{len(missing)} sample ids of {task} not found locally (data missing?)")
    return items, banks, sizes, durs


def initial_segments(task, item, durs, n_frames):
    if task == "vniah":
        return make_segments(item["film"], item["win_start"], item["duration"], N_SEGMENTS, n_frames, item["needle"])
    return make_segments(item["film"], 0.0, durs[item["film"]] - 0.5, N_SEGMENTS, n_frames, None, *LONG_HW)

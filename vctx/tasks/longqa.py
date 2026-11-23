"""Video-MME long subset: questions for the locally fetched videos (research use only, not redistributed)."""
import os

import pandas as pd

PARQUET = "data/videomme/videomme/test-00000-of-00001.parquet"


def load_questions(root, available: set):
    d = pd.read_parquet(os.path.join(root, PARQUET))
    d = d[(d.duration == "long") & d.videoID.isin(available)].sort_values("question_id")
    out = []
    for r in d.itertuples():
        opts = [o.split(". ", 1)[1] if o[:3] in ("A. ", "B. ", "C. ", "D. ") else o for o in r.options]
        out.append({"id": r.question_id, "film": r.videoID, "question": r.question, "options": list(opts),
                    "answer": r.answer, "task_type": r.task_type, "domain": r.domain})
    return out

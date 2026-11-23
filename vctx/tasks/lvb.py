"""LongVideoBench validation, questions on videos >= 20 min (research use, CC-BY-NC-SA 4.0; videos not redistributed).
Subtitles are not used."""
import json
import os


def load_questions(root, available: set):
    d = json.load(open(os.path.join(root, "data/lvb/lvb_val.json")))
    keep = set(json.load(open(os.path.join(root, "data/lvb/selected_ids.json"))))
    out = []
    for x in sorted(d, key=lambda x: x["id"]):
        vid = os.path.splitext(x["video_path"])[0]
        if x["id"] in keep and vid in available:
            out.append({"id": x["id"], "film": vid, "question": x["question"], "options": list(x["candidates"]),
                        "answer": "ABCDE"[x["correct_choice"]], "task_type": x["question_category"],
                        "domain": x["topic_category"]})
    return out

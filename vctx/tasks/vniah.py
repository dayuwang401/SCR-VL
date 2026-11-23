"""Synthetic needle-in-a-video-haystack (V-NIAH) multiple-choice questions over public-domain films."""
import random

from ..segments import Needle

WORDS = ["APPLE", "TIGER", "PIANO", "ROCKET", "CASTLE", "TULIP", "ZEBRA", "GUITAR", "LEMON", "ANCHOR", "BRIDGE",
         "CACTUS", "DRAGON", "FALCON", "GARLIC", "HAMMER", "IGLOO", "JACKET", "KETTLE", "LADDER", "MAGNET", "NAPKIN",
         "OYSTER", "PEPPER", "QUARTZ", "RABBIT", "SADDLE", "TURNIP", "VIOLIN", "WALNUT", "YOGURT", "CANDLE", "PARROT",
         "BASKET", "COMET", "MANGO", "ROBOT", "SPIDER", "TOMATO", "WIZARD"]
COLORS = [((200, 30, 30), (255, 255, 255)), ((20, 60, 200), (255, 255, 0)), ((20, 150, 60), (255, 255, 255)),
          ((240, 200, 0), (0, 0, 0)), ((120, 20, 160), (255, 255, 255)), ((240, 120, 0), (0, 0, 0))]
DURATIONS_MIN = [20, 40, 60]
QUESTION = ("At one point in the video, a full-screen colored title card showing a single large word appears for a "
            "few seconds. Which word is shown on that card?")


def make_samples(films: dict, n_per_cell: int, seed: int = 0):
    """films: name -> duration (s). Returns a list of dicts, ordered so any prefix is balanced across cells.
    Each (film, duration) cell has its own RNG, so adding a film does not change existing samples."""
    cells = []
    for film, fdur in sorted(films.items()):
        for dmin in DURATIONS_MIN:
            rng = random.Random(f"{seed}-{film}-{dmin}")
            D = dmin * 60.0
            cell = []
            for i in range(n_per_cell):
                win = rng.uniform(0, fdur - D - 1)
                t0 = rng.uniform(0.1, 0.9) * D
                dur = rng.uniform(2.0, 4.0)
                words = rng.sample(WORDS, 4)
                bg, fg = rng.choice(COLORS)
                ans = rng.randrange(4)
                words[0], words[ans] = words[ans], words[0]
                cell.append({"id": f"{film}-{dmin}m-{i:03d}", "film": film, "duration": D, "win_start": win,
                             "needle": Needle(t0, dur, words[ans], bg, fg), "options": words, "answer": "ABCD"[ans],
                             "question": QUESTION, "needle_frac": t0 / D})
            cells.append(cell)
    out = []
    for i in range(n_per_cell):
        for c in cells:
            out.append(c[i])
    return out

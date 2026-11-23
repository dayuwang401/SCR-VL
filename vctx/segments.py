"""Segment data structures, frame bank (pre-decoded 2 fps film frames) and needle rendering."""
import hashlib
import json
import os
from dataclasses import dataclass, field, asdict
from typing import Optional

import numpy as np
from PIL import Image, ImageDraw, ImageFont

BANK_FPS = 2.0
FRAME_H, FRAME_W = 308, 448  # multiples of 28 -> 11 x 16 merged tokens per temporal patch
FONT_PATH = os.path.join(os.path.dirname(__import__("matplotlib").__file__), "mpl-data/fonts/ttf/DejaVuSans-Bold.ttf")


def build_bank(video_path: str, out_path: str, fps: float = BANK_FPS, h: int = FRAME_H, w: int = FRAME_W):
    """Decode a video at `fps` frames/second, resized to h x w, into a uint8 .npy memmap."""
    import decord
    vr = decord.VideoReader(video_path, width=w, height=h, num_threads=8)
    src_fps = vr.get_avg_fps()
    dur = len(vr) / src_fps
    n = int(dur * fps)
    idx = np.clip(np.round((np.arange(n) + 0.5) / fps * src_fps).astype(int), 0, len(vr) - 1)
    arr = np.lib.format.open_memmap(out_path + ".tmp.npy", mode="w+", dtype=np.uint8, shape=(n, h, w, 3))
    for s in range(0, n, 256):
        arr[s:s + 256] = vr.get_batch(idx[s:s + 256].tolist()).asnumpy()
    arr.flush()
    del arr
    os.replace(out_path + ".tmp.npy", out_path)
    meta = {"video": os.path.basename(video_path), "size": os.path.getsize(video_path), "src_fps": src_fps,
            "duration": dur, "bank_fps": fps, "n": n, "h": h, "w": w}
    with open(out_path.replace(".npy", ".json"), "w") as f:
        json.dump(meta, f)
    return meta


class FrameBank:
    def __init__(self, npy_path: str):
        self.frames = np.load(npy_path, mmap_mode="r")
        with open(npy_path.replace(".npy", ".json")) as f:
            self.meta = json.load(f)
        self.fps = self.meta["bank_fps"]

    def at(self, t: float) -> np.ndarray:
        i = int(min(max(round(t * self.fps - 0.5), 0), len(self.frames) - 1))
        return np.asarray(self.frames[i])


@dataclass
class Needle:
    t0: float  # seconds, relative to the haystack window start
    dur: float
    word: str
    bg: tuple
    fg: tuple

    def covers(self, t: float) -> bool:
        return self.t0 <= t < self.t0 + self.dur


_needle_cache = {}


def render_needle(n: Needle) -> np.ndarray:
    key = (n.word, n.bg, n.fg)
    if key not in _needle_cache:
        img = Image.new("RGB", (FRAME_W, FRAME_H), tuple(n.bg))
        d = ImageDraw.Draw(img)
        font = ImageFont.truetype(FONT_PATH, 64)
        x0, y0, x1, y1 = d.textbbox((0, 0), n.word, font=font)
        d.text(((FRAME_W - (x1 - x0)) / 2 - x0, (FRAME_H - (y1 - y0)) / 2 - y0), n.word, font=font, fill=tuple(n.fg))
        _needle_cache[key] = np.asarray(img)
    return _needle_cache[key]


@dataclass
class Segment:
    """One context segment: a timestamp line plus `n_frames` frames sampled uniformly from [t0, t1)."""
    seg_id: int  # 1-based, stable under edits
    film: str
    win_start: float  # haystack window start in the film (s)
    t0: float  # relative to window start
    t1: float
    n_frames: int
    needle: Optional[Needle] = None
    h: int = FRAME_H
    w: int = FRAME_W

    def frame_times(self):
        step = (self.t1 - self.t0) / self.n_frames
        return [self.t0 + (i + 0.5) * step for i in range(self.n_frames)]

    @property
    def fps(self) -> float:
        return self.n_frames / (self.t1 - self.t0)

    def label(self) -> str:
        f = lambda s: "%02d:%02d:%02d" % (int(s) // 3600, int(s) % 3600 // 60, int(s) % 60)
        return f"Segment {self.seg_id} <t={f(self.t0)}-{f(self.t1)}>"

    def has_needle(self) -> bool:
        return self.needle is not None and any(self.needle.covers(t) for t in self.frame_times())

    def overlaps_needle(self) -> bool:
        return self.needle is not None and self.t0 < self.needle.t0 + self.needle.dur and self.needle.t0 < self.t1

    def frames(self, bank: FrameBank) -> np.ndarray:
        out = []
        for t in self.frame_times():
            if self.needle is not None and self.needle.covers(t):
                out.append(render_needle(self.needle))
            else:
                out.append(bank.at(self.win_start + t))
        return np.stack(out)

    def content_key(self, film_size: int, proc_cfg: str) -> str:
        # Needle only matters if one of the sampled frames hits it.
        nd = asdict(self.needle) if self.has_needle() else None
        payload = [self.film, film_size, round(self.win_start + self.t0, 3), round(self.win_start + self.t1, 3),
                   self.n_frames, self.h, self.w, nd, proc_cfg]
        return hashlib.sha256(json.dumps(payload, sort_keys=True, default=list).encode()).hexdigest()


def make_segments(film, win_start, duration, n_segments, n_frames, needle=None, h=FRAME_H, w=FRAME_W):
    L = duration / n_segments
    return [Segment(i + 1, film, win_start, i * L, (i + 1) * L, n_frames, needle, h, w) for i in range(n_segments)]

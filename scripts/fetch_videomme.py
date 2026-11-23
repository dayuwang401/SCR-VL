"""Fetch a deterministic subset of Video-MME *long* videos by range-reading the chunked zips on HF (no full download).
Research use only; videos are not redistributed."""
import json
import os
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
from huggingface_hub import HfFileSystem

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data/videomme")
N_VIDEOS = int(sys.argv[1]) if len(sys.argv) > 1 else 60

d = pd.read_parquet(os.path.join(OUT, "videomme/test-00000-of-00001.parquet"))
long_ids = sorted(d[d.duration == "long"].videoID.unique())
want = set(long_ids[:N_VIDEOS])
os.makedirs(os.path.join(OUT, "videos"), exist_ok=True)

# 1) locate every wanted member (reads only the zip central directories)
fs = HfFileSystem()
where = {}
for c in range(1, 21):
    path = f"datasets/lmms-lab/Video-MME/videos_chunked_{c:02d}.zip"
    with fs.open(path, "rb", block_size=2 ** 20) as fh:
        for info in zipfile.ZipFile(fh).infolist():
            vid = os.path.splitext(os.path.basename(info.filename))[0]
            if vid in want and vid not in where:
                where[vid] = (path, info.filename, info.file_size)
    print("indexed chunk", c, len(where), flush=True)
    if len(where) == len(want):
        break


def fetch(vid):
    path, name, size = where[vid]
    dst = os.path.join(OUT, "videos", vid + ".mp4")
    if os.path.exists(dst) and os.path.getsize(dst) == size:
        return vid, "exists"
    for attempt in range(3):
        try:
            with HfFileSystem().open(path, "rb", block_size=16 * 2 ** 20) as fh, zipfile.ZipFile(fh) as z, \
                    z.open(name) as src, open(dst + ".part", "wb") as f:
                while True:
                    b = src.read(16 * 2 ** 20)
                    if not b:
                        break
                    f.write(b)
            os.replace(dst + ".part", dst)
            return vid, size
        except Exception as e:  # retry on transient network errors
            err = repr(e)
    return vid, "FAILED " + err


with ThreadPoolExecutor(8) as ex:
    for vid, res in ex.map(fetch, sorted(where)):
        print(vid, res, flush=True)
json.dump(where, open(os.path.join(OUT, "fetched.json"), "w"), indent=1)
print("done", len(where))

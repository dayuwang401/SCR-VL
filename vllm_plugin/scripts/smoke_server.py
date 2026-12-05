"""Two-turn chat against a running `python -m scr_vl_vllm` server (OpenAI API).

Turn 2 deletes some segments; the scheduler log on the server must show a plan with relocations.
    python scripts/smoke_server.py --port 10000
"""
import argparse
import base64
import io
import json
import os
import sys
import time
import urllib.request

sys.path.insert(0, os.environ.get("VCTX_ROOT", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))


def video_url(frames):
    import numpy as np
    from PIL import Image
    # the OpenAI video API takes a file; a list of JPEG frames as "video/jpeg" base64 parts is the
    # simplest portable form vLLM accepts
    parts = []
    for f in frames:
        b = io.BytesIO()
        Image.fromarray(np.asarray(f)).save(b, format="JPEG", quality=95)
        parts.append(base64.b64encode(b.getvalue()).decode())
    return "data:video/jpeg;base64," + ",".join(parts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=10000)
    ap.add_argument("--segments", type=int, default=8)
    a = ap.parse_args()
    from vctx.runtime import load_banks
    from vctx.segments import make_segments
    banks, sizes, durs = load_banks(os.path.join(os.environ.get("VCTX_ROOT", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))), "data/bank"))
    film = sorted(banks)[0]
    segs = make_segments(film, 30.0, 600.0, a.segments, 8)
    url = f"http://127.0.0.1:{a.port}/v1/chat/completions"
    model = json.load(urllib.request.urlopen(f"http://127.0.0.1:{a.port}/v1/models"))["data"][0]["id"]

    def ask(ss):
        content = [{"type": "text", "text": f"The video below is given as {len(segs)} numbered segments.\n"}]
        for s in ss:
            content.append({"type": "text", "text": s.label() + ": "})
            content.append({"type": "video_url", "video_url": {"url": video_url(s.frames(banks[s.film]))}})
        content.append({"type": "text", "text": "\nWhat is shown? Answer in five words."})
        body = {"model": model, "messages": [{"role": "user", "content": content}], "max_tokens": 12,
                "temperature": 0, "vllm_xargs": {"scr_session": "smoke-1"}}
        req = urllib.request.Request(url, json.dumps(body).encode(), {"content-type": "application/json"})
        t = time.perf_counter()
        r = json.load(urllib.request.urlopen(req, timeout=600))
        return r["choices"][0]["message"]["content"], r["usage"]["prompt_tokens"], time.perf_counter() - t

    print("turn1", ask(segs), flush=True)
    print("turn2", ask([s for s in segs if s.seg_id % 2 == 1 or s.seg_id == 2]), flush=True)


if __name__ == "__main__":
    main()

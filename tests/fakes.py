"""A deterministic CPU stand-in for vctx.bench.backend.Backend, so track logic can be tested without a GPU."""
import hashlib
from types import SimpleNamespace

import torch


def _h(s):
    return int(hashlib.md5(s.encode()).hexdigest()[:8], 16)


class FakeBackend:
    COST = {"prefill_tokens": 0, "attn_ctx": 0, "vit_frames": 0, "decode_steps": 0, "llm_calls": 0, "vit_calls": 0}

    def __init__(self, banks=None, sizes=None, loc_reply="1, 3]"):
        self.loc_reply = loc_reply
        self.calls = []
        self.cost = dict(self.COST)

    def new_question(self):
        self.calls.append("new")
        self.cost = dict(self.COST)

    def blocks(self, segs, item):
        return [SimpleNamespace(key=f"{item['id']}|{s.seg_id}|{s.n_frames}") for s in segs]

    @staticmethod
    def same(a, b):
        return [x.key for x in a] == [x.key for x in b]

    def warmup(self, blocks):
        pass

    def initial(self, blocks):
        self.cost["prefill_tokens"] += 100
        self.cost["llm_calls"] += 1
        return SimpleNamespace(keys=[b.key for b in blocks]), {"latency": 1.0, "vit_time": 0.5, "computed_tokens": 100}

    def n_tokens(self, blocks):
        return 10 * len(blocks)

    def probe(self, old, blocks, prompt, max_new=32, max_think=0, seed=0):
        self.cost["llm_calls"] += 1
        self.calls.append("probe")
        return "UNKNOWN", ""

    def rebuild(self, name, params, old, blocks):
        self.calls.append(name)
        self.cost["llm_calls"] += 1
        cost = {"full": 2.0, "prefix": 1.8, "scr": 1.0}.get(name, 1.5)
        return (SimpleNamespace(keys=[b.key for b in blocks], how=name),
                {"latency": cost, "vit_time": 0.4, "computed_tokens": int(100 * cost), "relocated_tokens": 0,
                 "peak_mem_gb": 1.0})

    def generate(self, state, prompt, max_new=24):
        return self.loc_reply

    def think(self, state, prompt, max_think=1024, then="", max_after=24, seed=0):
        return self.loc_reply, "fake thought"

    def answer(self, state, n_options, think_budget=0, seed=0, top=5):
        k = _h("|".join(state.keys)) % n_options
        lg = torch.zeros(10)
        lg[k] = 5.0
        if getattr(state, "how", "") == "scr":
            lg[(k + 1) % 10] = 1.0  # small, deterministic divergence from the reference
        pr = torch.softmax(lg[:n_options], -1)
        return {"pred": "ABCDE"[k], "opt_probs": [round(float(x), 4) for x in pr], "top_tokens": []}, lg

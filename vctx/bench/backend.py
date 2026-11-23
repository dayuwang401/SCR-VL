"""Real model backend used by the CLI. Tests use a fake backend with the same methods (tests/fakes.py)."""
import torch
import torch.nn.functional as F

from ..engine import new_stats
from ..runtime import ANSWER_PROMPT, build_blocks, load_model, make_engine, option_ids

ANS_THINK = ("Think, then answer with the option's letter from the given choices.<|im_end|>\n"
             "<|im_start|>assistant\n<think>\n")
END_THINK = "</think>"


COST_KEYS = ("prefill_tokens", "attn_ctx", "vit_frames", "decode_steps", "llm_calls", "vit_calls")


class Backend:
    """包装 Engine，并累计**整道题全部模型调用**的算力账：初始 prefill、每一次 probe、每一次生成、最终重建都算在内。
    edit 线只看分数，但多次调用是有代价的，所以成本必须一起记录，才能和 baseline 公平比较。"""

    def __init__(self, banks, sizes, device="cuda:0"):
        model, proc = load_model(device)
        self.eng = make_engine(model, proc, banks, sizes)
        self.cost = dict.fromkeys(COST_KEYS, 0)
        _fwd, _vis = self.eng.forward, self.eng.vis

        def forward(cache, emb, pos, st):
            start, L = cache.get_seq_length(), emb.shape[0]
            self.cost["prefill_tokens"] += L
            self.cost["attn_ctx"] += L * start + L * (L + 1) // 2
            self.cost["decode_steps"] += 1 if L == 1 else 0
            self.cost["llm_calls"] += 1
            return _fwd(cache, emb, pos, st)

        def vis(b, st, use_cache=False, store=False):
            before = st.get("vit_frames", 0)
            out = _vis(b, st, use_cache, store)
            self.cost["vit_frames"] += st.get("vit_frames", 0) - before
            self.cost["vit_calls"] += 1
            return out

        self.eng.forward, self.eng.vis = forward, vis
        self.tok = self.eng.tok
        self.g = torch.Generator(device=self.eng.dev)
        self.end_think = self.tok.convert_tokens_to_ids(END_THINK)

    # ---- context construction ----
    def new_question(self):
        self.eng.vitcache.clear()
        self.cost = dict.fromkeys(COST_KEYS, 0)

    def blocks(self, segs, item):
        return build_blocks(self.eng, segs, item)

    @staticmethod
    def same(a, b):
        return [x.key for x in a] == [x.key for x in b]

    def warmup(self, blocks):
        self.eng.run_full(blocks)

    def initial(self, blocks):
        st, _, stats = self.eng.run_full(blocks, store_vit=True)
        return st, stats

    def n_tokens(self, blocks):
        return sum(len(b.ids) for b in blocks)

    def rebuild(self, name, params, old, blocks):
        from ..infra import REBUILDERS
        st, _, stats = REBUILDERS[name](self.eng, old, blocks, **params)
        return st, stats

    @torch.no_grad()
    def probe(self, old, blocks, prompt, max_new=32, max_think=0, seed=0):
        """Temporary context: rebuild from `old` with the frozen exact rebuilder, ask, then drop the cache."""
        from ..infra import EDIT_TRACK_REBUILDER
        st, _ = self.rebuild(EDIT_TRACK_REBUILDER, {}, old, blocks)
        try:
            if max_think:
                return self.think(st, prompt, max_think=max_think, then="", max_after=max_new, seed=seed)
            return self.generate(st, prompt, max_new=max_new), ""
        finally:
            del st
            torch.cuda.empty_cache()

    # ---- generation ----
    def _feed(self, state, ids, p):
        e = self.eng
        emb = e.lm.embed_tokens(torch.tensor(ids, device=e.dev))
        pos = torch.arange(p, p + len(ids)).view(1, -1).expand(3, -1)
        return e.forward(state.cache, emb, pos, new_stats()), p + len(ids)

    def _sample(self, h, T=0.6, top_p=0.95, top_k=20):
        v, i = (self.eng.logits(h) / T).topk(top_k)
        pr = torch.softmax(v, -1)
        pr = pr * ((pr.cumsum(-1) - pr) < top_p)
        return int(i[torch.multinomial(pr / pr.sum(), 1, generator=self.g)])

    @torch.no_grad()
    def generate(self, state, prompt, max_new=24):
        return self.eng.generate(state, prompt, max_new=max_new)

    @torch.no_grad()
    def _think(self, state, prompt, max_think, seed):
        """Sampled reasoning until </think> (or budget), then '</think>\\n\\n' is fed. Cache is NOT cropped."""
        self.g.manual_seed(seed)
        p = int(state.pos.max()) + 1
        h, p = self._feed(state, self.tok(prompt, add_special_tokens=False).input_ids, p)
        out = []
        for _ in range(max_think):
            t = self._sample(h)
            if t == self.end_think or t in self.eng.eos:
                break
            out.append(t)
            h, p = self._feed(state, [t], p)
        tail = ([] if out and self.tok.decode(out[-1:]).endswith("\n") else self.tok("\n").input_ids)
        h, p = self._feed(state, tail + [self.end_think] + self.tok("\n\n", add_special_tokens=False).input_ids, p)
        return out, h, p

    @torch.no_grad()
    def think(self, state, prompt, max_think=1024, then="", max_after=24, seed=0):
        L0 = state.cache.get_seq_length()
        out, h, p = self._think(state, prompt, max_think, seed)
        if then:
            h, p = self._feed(state, self.tok(then, add_special_tokens=False).input_ids, p)
        ans = []
        for _ in range(max_after):
            t = int(self.eng.logits(h).argmax())
            if t in self.eng.eos:
                break
            ans.append(t)
            h, p = self._feed(state, [t], p)
        state.cache.crop(L0)
        return self.tok.decode(ans), self.tok.decode(out)

    @torch.no_grad()
    def answer(self, state, n_options, think_budget=0, seed=0, top=5):
        """Returns (record, logits) — logits are the full-vocabulary scores at the answer position (for KL)."""
        oid = option_ids(self.tok, n_options)
        thought = None
        if think_budget:
            L0 = state.cache.get_seq_length()
            out, h, _ = self._think(state, ANS_THINK, think_budget, seed)
            lg = self.eng.logits(h)
            state.cache.crop(L0)
            thought = self.tok.decode(out)
        else:
            lg = self.eng.answer_logits(state, ANSWER_PROMPT)
        pr = torch.softmax(lg[oid], -1)
        lp = F.log_softmax(lg, -1)
        v, i = lp.topk(top)
        rec = {"pred": "ABCDE"[int(pr.argmax())], "opt_probs": [round(float(x), 4) for x in pr],
               "top_tokens": [[self.tok.decode([int(t)]), round(float(x), 3)] for x, t in zip(v, i)]}
        if thought is not None:
            rec["thought"] = thought
            rec["think_tokens"] = len(self.tok(thought, add_special_tokens=False).input_ids)
        return rec, lg.float()

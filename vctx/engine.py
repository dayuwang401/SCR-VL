"""Context rebuild after a mid-context edit: `full`, `prefix` and `scr` (SCR-VL) behind one interface."""
import hashlib
import json
import time
from dataclasses import dataclass
from typing import Optional

import torch
from transformers import DynamicCache

from .kvops import append_kv, shift_keys, slice_kv
from .positions import block_slices, layout_positions, uniform_delta
from .segments import Segment
from .vitcache import ViTCache


def _h(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


@dataclass
class Block:
    kind: str  # "text" | "seg"
    key: str  # content hash
    ids: torch.Tensor  # (L,) cpu long
    seg: Optional[Segment] = None
    grid: Optional[torch.Tensor] = None  # (3,) t, h, w in ViT patches
    spg: float = 0.0  # seconds per temporal grid


@dataclass
class State:
    blocks: list
    slices: list
    pos: torch.Tensor  # (3, L)
    cache: DynamicCache


def new_stats():
    return {"computed_tokens": 0, "attn_ctx": 0, "reused_prefix_tokens": 0, "relocated_tokens": 0, "n_reloc": 0,
            "n_reloc_candidates": 0, "delta_fail": 0, "vit_frames": 0, "vit_time": 0.0, "latency": 0.0,
            "peak_mem_gb": 0.0}


class Engine:
    def __init__(self, model, processor, banks: dict, film_sizes: dict):
        self.model, self.proc, self.tok = model, processor, processor.tokenizer
        self.banks, self.film_sizes = banks, film_sizes
        cfg = model.config
        self.vpad, self.vstart, self.vend = cfg.video_token_id, cfg.vision_start_token_id, cfg.vision_end_token_id
        self.lm = model.model
        self.inv_freq = self.lm.rotary_emb.inv_freq
        self.att_scale = self.lm.rotary_emb.attention_scaling
        self.mrope_section = cfg.rope_scaling["mrope_section"]
        ip = processor.image_processor
        self.tps, self.patch, self.merge = ip.temporal_patch_size, ip.patch_size, ip.merge_size
        self.proc_cfg = json.dumps({"patch": ip.patch_size, "tps": ip.temporal_patch_size, "merge": ip.merge_size,
                                    "mean": ip.image_mean, "std": ip.image_std})
        self.vitcache = ViTCache()
        self.dev = model.device
        self.eos = {self.tok.convert_tokens_to_ids("<|im_end|>"), self.tok.eos_token_id}

    # ---------------- blocks ----------------
    def text_block(self, text: str) -> Block:
        ids = torch.tensor(self.tok(text, add_special_tokens=False).input_ids, dtype=torch.long)
        return Block("text", _h("text:" + text), ids)

    def seg_block(self, seg: Segment) -> Block:
        assert seg.n_frames % self.tps == 0
        label = self.tok(seg.label() + ": ", add_special_tokens=False).input_ids
        nl = self.tok("\n", add_special_tokens=False).input_ids
        grid = torch.tensor([seg.n_frames // self.tps, seg.h // self.patch, seg.w // self.patch])
        n_vis = int(grid.prod()) // (self.merge ** 2)
        ids = torch.tensor(label + [self.vstart] + [self.vpad] * n_vis + [self.vend] + nl, dtype=torch.long)
        key = _h(seg.label() + "|" + seg.content_key(self.film_sizes[seg.film], self.proc_cfg))
        return Block("seg", key, ids, seg, grid, self.tps / seg.fps)

    def layout(self, blocks):
        ids = torch.cat([b.ids for b in blocks])
        grids = [b.grid for b in blocks if b.kind == "seg"]
        spgs = [b.spg for b in blocks if b.kind == "seg"]
        pos = layout_positions(self.model, ids, grids, spgs)
        return ids, block_slices(blocks), pos

    # ---------------- vision ----------------
    def vis(self, b: Block, st, use_cache=False, store=False):
        if use_cache:
            e = self.vitcache.get(b.key)
            if e is not None:
                return e
        frames = b.seg.frames(self.banks[b.seg.film])
        torch.cuda.synchronize()
        t = time.perf_counter()
        out = self.proc.image_processor(images=None, videos=[frames], return_tensors="pt")
        grid = out["video_grid_thw"]
        assert grid[0].tolist() == b.grid.tolist(), (grid, b.grid)
        e = self.model.visual(out["pixel_values_videos"].to(self.dev, self.model.visual.dtype), grid_thw=grid.to(self.dev))
        torch.cuda.synchronize()
        st["vit_time"] += time.perf_counter() - t
        st["vit_frames"] += b.seg.n_frames
        if store:
            self.vitcache.put(b.key, e)
        return e

    def embed(self, blocks, st, use_cache=False, store=False):
        parts = []
        for b in blocks:
            ids = b.ids.to(self.dev)
            e = self.lm.embed_tokens(ids)
            if b.kind == "seg":
                v = self.vis(b, st, use_cache, store)
                e = e.clone()
                e[ids == self.vpad] = v.to(e.dtype)
            parts.append(e)
        return torch.cat(parts)

    # ---------------- LM ----------------
    def forward_hidden(self, cache, emb, pos, st):
        """Prefill `emb` on top of `cache`; returns the hidden states of ALL positions, shape (L, d)."""
        start = cache.get_seq_length()
        L = emb.shape[0]
        cp = torch.arange(start, start + L, device=self.dev)
        out = self.lm(inputs_embeds=emb[None], position_ids=pos[:, None].to(self.dev), past_key_values=cache,
                      use_cache=True, cache_position=cp)
        st["computed_tokens"] += L
        st["attn_ctx"] += L * start + L * (L + 1) // 2
        return out.last_hidden_state[0]

    def forward(self, cache, emb, pos, st):
        return self.forward_hidden(cache, emb, pos, st)[-1]

    def logits(self, h):
        return self.model.lm_head(h).float()

    def _begin(self):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(self.dev)
        return time.perf_counter()

    def _end(self, st, t0):
        torch.cuda.synchronize()
        st["latency"] = time.perf_counter() - t0
        st["peak_mem_gb"] = torch.cuda.max_memory_allocated(self.dev) / 2 ** 30

    @staticmethod
    def common_prefix(old_blocks, new_blocks):
        j = 0
        while j < min(len(old_blocks), len(new_blocks)) and old_blocks[j].key == new_blocks[j].key:
            j += 1
        return j

    # ---------------- rebuild paths ----------------
    @torch.no_grad()
    def run_full(self, blocks, store_vit=False):
        """Exact: prefill the whole new sequence (ViT on every segment)."""
        st = new_stats()
        t0 = self._begin()
        _, sl, pos = self.layout(blocks)
        cache = DynamicCache()
        h = self.forward(cache, self.embed(blocks, st, use_cache=False, store=store_vit), pos, st)
        lg = self.logits(h)
        self._end(st, t0)
        return State(blocks, sl, pos, cache), lg, st

    @torch.no_grad()
    def run_prefix(self, old: State, blocks):
        """Exact: reuse KV up to the first differing block, recompute everything after it."""
        st = new_stats()
        t0 = self._begin()
        _, sl, pos = self.layout(blocks)
        j = self.common_prefix(old.blocks, blocks)
        assert j < len(blocks)
        a = sl[j][0]
        cache = DynamicCache()
        append_kv(cache, *slice_kv(old.cache, 0, a))
        st["reused_prefix_tokens"] = a
        h = self.forward(cache, self.embed(blocks[j:], st, use_cache=False), pos[:, a:], st)
        lg = self.logits(h)
        self._end(st, t0)
        return State(blocks, sl, pos, cache), lg, st

    ORDERS = {"size": lambda i, b, sl: (-len(b.ids), i),      # largest segments first (default)
              "small": lambda i, b, sl: (len(b.ids), i),       # smallest first
              "early": lambda i, b, sl: (sl[0], i),            # earliest in the new sequence first
              "late": lambda i, b, sl: (-sl[0], i)}            # latest first

    def _repair_split(self, block, span, r, how):
        """Which tokens of a relocated block are recomputed instead of copied: (head_lo, head_hi, copy_lo, copy_hi)
        as offsets inside the block. `how`: head = the first r tokens, tail = the last r, vis = up to the r-th
        visual token (the earlier r-on-the-label experiment showed the error sits in the visual tokens)."""
        n = span
        if r <= 0 or n <= 1:
            return 0, 0, 0, n
        if how == "tail":
            r = min(r, n - 1)
            return n - r, n, 0, n - r
        if how == "vistail":                                  # the last r visual tokens (tail repair, visual only)
            vis = (block.ids == self.vpad).nonzero().flatten().tolist()
            if not vis:
                return 0, 0, 0, n
            cut = max(vis[-min(r, len(vis))], 1)
            return cut, n, 0, cut
        if how == "vis":
            vis = (block.ids == self.vpad).nonzero().flatten().tolist()
            if not vis:
                return 0, 0, 0, n
            cut = min(vis[min(r, len(vis)) - 1] + 1, n - 1)
            return 0, cut, cut, n
        return 0, min(r, n - 1), min(r, n - 1), n

    @torch.no_grad()
    def run_scr(self, old: State, blocks, K=6, r=0, order="size", repair="head", protect=0):
        """SCR-VL: exact prefix reuse, then up to K surviving segments are moved by re-rotating their cached keys by Δ
        (values unchanged); all other blocks are prefilled on top of the rebuilt cache.

        order   which survivors are preferred when more than K are available (see ORDERS)
        r       how many tokens of each relocated block are recomputed instead of copied
        repair  where those r tokens sit inside the block: head | tail | vis | vistail
        protect never relocate the last `protect` survivors: they sit closest to the question, which attends to them
                most strongly, so they are recomputed with the correct left context
        """
        st = new_stats()
        t0 = self._begin()
        _, sl, pos = self.layout(blocks)
        j = self.common_prefix(old.blocks, blocks)
        assert j < len(blocks)
        oldmap = {b.key: i for i, b in enumerate(old.blocks)}
        cands = [i for i in range(j, len(blocks)) if blocks[i].kind == "seg" and blocks[i].key in oldmap]
        st["n_reloc_candidates"] = len(cands)
        if protect:
            cands = cands[:-protect] if protect < len(cands) else []
        reloc = {}
        key = self.ORDERS[order]
        for i in sorted(cands, key=lambda i: key(i, blocks[i], sl[i]))[:K]:
            oi = oldmap[blocks[i].key]
            d = uniform_delta(old.pos, old.slices[oi], pos, sl[i])
            if d is None:  # internal structure changed: not a pure shift, recompute instead
                st["delta_fail"] += 1
                continue
            reloc[i] = (oi, d)
        st["n_reloc"] = len(reloc)
        st["deltas"] = sorted(d for _, d in reloc.values())
        st["reloc_ids"] = sorted(blocks[i].seg.seg_id for i in reloc)

        a = sl[j][0]
        cache = DynamicCache()
        append_kv(cache, *slice_kv(old.cache, 0, a))
        st["reused_prefix_tokens"] = a
        pending, h = [], None

        def flush():
            nonlocal h
            if pending:
                emb = self.embed([blocks[x] for x in pending], st, use_cache=True)
                h = self.forward(cache, emb, pos[:, sl[pending[0]][0]:sl[pending[-1]][1]], st)
                pending.clear()

        for i in range(j, len(blocks)):
            if i not in reloc:
                pending.append(i)
                continue
            flush()
            oi, d = reloc[i]
            (oa, ob), (na, nb) = old.slices[oi], sl[i]
            hlo, hhi, clo, chi = self._repair_split(blocks[i], nb - na, r, repair)
            emb = self.embed([blocks[i]], st, use_cache=True) if hhi > hlo else None
            for lo, hi, is_new in ((hlo, hhi, True), (clo, chi, False)) if hlo <= clo else \
                                  ((clo, chi, False), (hlo, hhi, True)):
                if hi <= lo:
                    continue
                if is_new:  # boundary repair: recompute these tokens against the new left context
                    h = self.forward(cache, emb[lo:hi], pos[:, na + lo:na + hi], st)
                else:
                    ks, vs = slice_kv(old.cache, oa + lo, oa + hi)
                    ks = [shift_keys(k, (d, d, d), self.inv_freq, self.mrope_section) for k in ks]
                    append_kv(cache, ks, vs)
                    st["relocated_tokens"] += hi - lo
        flush()
        assert cache.get_seq_length() == sl[-1][1]
        lg = self.logits(h)
        self._end(st, t0)
        return State(blocks, sl, pos, cache), lg, st

    # ---------------- continuations on a built state ----------------
    def _tail_forward(self, state, ids, st):
        p0 = int(state.pos.max()) + 1
        pos = torch.arange(p0, p0 + len(ids)).view(1, -1).expand(3, -1)
        emb = self.lm.embed_tokens(torch.tensor(ids, device=self.dev))
        return self.forward(state.cache, emb, pos, st), p0 + len(ids)

    @torch.no_grad()
    def answer_logits(self, state, text):
        """Logits after appending `text` (text only); the cache is cropped back afterwards."""
        L0 = state.cache.get_seq_length()
        h, _ = self._tail_forward(state, self.tok(text, add_special_tokens=False).input_ids, new_stats())
        lg = self.logits(h)
        state.cache.crop(L0)
        return lg

    @torch.no_grad()
    def generate(self, state, text, max_new=24):
        L0 = state.cache.get_seq_length()
        st = new_stats()
        h, p = self._tail_forward(state, self.tok(text, add_special_tokens=False).input_ids, st)
        out = []
        for _ in range(max_new):
            t = int(self.logits(h).argmax())
            if t in self.eos:
                break
            out.append(t)
            emb = self.lm.embed_tokens(torch.tensor([t], device=self.dev))
            h = self.forward(state.cache, emb, torch.full((3, 1), p), st)
            p += 1
        state.cache.crop(L0)
        return self.tok.decode(out)

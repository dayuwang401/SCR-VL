"""Qwen3-VL variant of the engine: per-temporal-patch timestamp tokens, DeepStack visual features, interleaved M-RoPE.

The rebuild paths (run_full / run_prefix / run_scr) are inherited unchanged; only block construction, positions,
vision encoding and the LM forward differ."""
import time

import torch
from transformers.models.qwen3_vl.video_processing_qwen3_vl import smart_resize

from .engine import Block, Engine, _h
from .vitcache import ViTCache


class Emb:
    """Token embeddings of a chunk plus its visual-token mask and per-layer DeepStack features (visual tokens only)."""

    def __init__(self, emb, vmask, ds):
        self.emb, self.vmask, self.ds = emb, vmask, ds
        self.shape = emb.shape

    def __getitem__(self, sl):
        """Slice tokens and the matching rows of the DeepStack features (which only cover visual tokens)."""
        a, b, step = sl.indices(self.emb.shape[0])
        assert step == 1
        va, vb = int(self.vmask[:a].sum()), int(self.vmask[:b].sum())
        return Emb(self.emb[a:b], self.vmask[a:b], [d[va:vb] for d in self.ds] if self.ds else self.ds)


class Engine3(Engine):
    def __init__(self, model, processor, banks: dict, film_sizes: dict):
        self.model, self.proc, self.tok = model, processor, processor.tokenizer
        self.banks, self.film_sizes = banks, film_sizes
        cfg = model.config
        self.vpad, self.vstart, self.vend = cfg.video_token_id, cfg.vision_start_token_id, cfg.vision_end_token_id
        self.lm = model.model.language_model
        self.visual = model.model.visual
        self.inv_freq = self.lm.rotary_emb.inv_freq
        self.att_scale = self.lm.rotary_emb.attention_scaling
        # Interleaved M-RoPE: the layout differs from Qwen2.5-VL, but we only ever shift all three components by the
        # same Δ, in which case every frequency pair is rotated by Δ·θ_i regardless of layout.
        self.mrope_section = cfg.text_config.rope_scaling["mrope_section"]
        vp = processor.video_processor
        self.tps, self.patch, self.merge = vp.temporal_patch_size, vp.patch_size, vp.merge_size
        self.vp = vp
        self.proc_cfg = f"qwen3vl|{vp.patch_size}|{vp.temporal_patch_size}|{vp.merge_size}|{vp.image_mean}|{vp.image_std}"
        self.vitcache = ViTCache()
        self.dev = model.device
        self.eos = {self.tok.convert_tokens_to_ids("<|im_end|>"), self.tok.eos_token_id}

    def _hw(self, seg):
        f = self.patch * self.merge
        h, w = smart_resize(seg.n_frames, seg.h, seg.w, temporal_factor=self.tps, factor=f,
                            min_pixels=self.vp.size["shortest_edge"], max_pixels=self.vp.size["longest_edge"])
        return h, w

    def seg_block(self, seg) -> Block:
        assert seg.n_frames % self.tps == 0
        h, w = self._hw(seg)
        grid = torch.tensor([seg.n_frames // self.tps, h // self.patch, w // self.patch])
        per = int(grid[1] * grid[2]) // (self.merge ** 2)
        ids = self.tok(seg.label() + ": ", add_special_tokens=False).input_ids
        times = seg.frame_times()
        for j in range(int(grid[0])):  # timestamp of a temporal patch = mean of its first and last frame
            ts = (times[j * self.tps] + times[j * self.tps + self.tps - 1]) / 2
            ids += self.tok(f"<{ts:.1f} seconds>", add_special_tokens=False).input_ids
            ids += [self.vstart] + [self.vpad] * per + [self.vend]
        ids += self.tok("\n", add_special_tokens=False).input_ids
        key = _h(seg.label() + "|" + seg.content_key(self.film_sizes[seg.film], self.proc_cfg))
        return Block("seg", key, torch.tensor(ids, dtype=torch.long), seg, grid, 0.0)

    def layout(self, blocks):
        from .positions import block_slices
        ids = torch.cat([b.ids for b in blocks])
        grids = [b.grid for b in blocks if b.kind == "seg"]
        vgt = torch.stack(grids) if grids else None
        pos, _ = self.model.model.get_rope_index(ids[None], None, vgt, None)
        return ids, block_slices(blocks), pos[:, 0]

    def vis(self, b, st, use_cache=False, store=False):
        if use_cache:
            e = self.vitcache.get(b.key)
            if e is not None:
                return e
        frames = b.seg.frames(self.banks[b.seg.film])
        torch.cuda.synchronize()
        t = time.perf_counter()
        out = self.vp(videos=[torch.from_numpy(frames).permute(0, 3, 1, 2)], do_sample_frames=False,
                      return_tensors="pt")
        grid = out["video_grid_thw"]
        assert grid[0].tolist() == b.grid.tolist(), (grid, b.grid)
        emb, ds = self.visual(out["pixel_values_videos"].to(self.dev, self.visual.dtype), grid_thw=grid.to(self.dev))
        torch.cuda.synchronize()
        st["vit_time"] += time.perf_counter() - t
        st["vit_frames"] += b.seg.n_frames
        e = (emb, ds)
        if store:
            self.vitcache.put(b.key, e)
        return e

    def embed(self, blocks, st, use_cache=False, store=False):
        parts, masks, ds_parts = [], [], []
        for b in blocks:
            ids = b.ids.to(self.dev)
            e = self.lm.embed_tokens(ids)
            m = ids == self.vpad
            if b.kind == "seg":
                v, ds = self.vis(b, st, use_cache, store)
                e = e.clone()
                e[m] = v.to(e.dtype)
                ds_parts.append(ds)
            parts.append(e)
            masks.append(m)
        ds = [torch.cat([d[i] for d in ds_parts]) for i in range(len(ds_parts[0]))] if ds_parts else None
        return Emb(torch.cat(parts), torch.cat(masks), ds)

    def forward_hidden(self, cache, emb, pos, st):
        if not isinstance(emb, Emb):
            emb = Emb(emb, torch.zeros(emb.shape[0], dtype=torch.bool, device=emb.device), None)
        start = cache.get_seq_length()
        L = emb.shape[0]
        cp = torch.arange(start, start + L, device=self.dev)
        has_vis = emb.ds is not None and bool(emb.vmask.any())
        out = self.lm(inputs_embeds=emb.emb[None], position_ids=pos[:, None].to(self.dev), past_key_values=cache,
                      use_cache=True, cache_position=cp,
                      visual_pos_masks=emb.vmask[None] if has_vis else None,
                      deepstack_visual_embeds=[d.to(emb.emb.dtype) for d in emb.ds] if has_vis else None)
        st["computed_tokens"] += L
        st["attn_ctx"] += L * start + L * (L + 1) // 2
        return out.last_hidden_state[0]

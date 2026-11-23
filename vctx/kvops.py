"""KV-cache slicing / concatenation and the M-RoPE shift of cached (already rotated) keys."""
import torch


def rotate_half(x):
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2:]
    return torch.cat((-x2, x1), dim=-1)


def mrope_cos_sin(inv_freq: torch.Tensor, delta3, mrope_section):
    """cos/sin of shape (head_dim,) for a shift of (Δt, Δh, Δw), laid out as apply_multimodal_rotary_pos_emb does.

    The rotary module builds emb = cat(freqs, freqs) per component; the attention then takes, for the i-th chunk of
    `mrope_section * 2`, the chunk from component i % 3.
    """
    d = torch.tensor(delta3, dtype=torch.float32, device=inv_freq.device).view(3, 1)
    freqs = d * inv_freq.float().view(1, -1)  # (3, head_dim/2)
    emb = torch.cat((freqs, freqs), dim=-1)  # (3, head_dim)
    cos, sin = emb.cos(), emb.sin()
    sec = list(mrope_section) * 2
    cos = torch.cat([m[i % 3] for i, m in enumerate(cos.split(sec, dim=-1))], dim=-1)
    sin = torch.cat([m[i % 3] for i, m in enumerate(sin.split(sec, dim=-1))], dim=-1)
    return cos, sin


def shift_keys(k: torch.Tensor, delta3, inv_freq, mrope_section, attention_scaling: float = 1.0):
    """R(p+Δ) k = R(Δ) R(p) k: rotate already-rotated keys (..., head_dim) by Δ. Computed in fp32."""
    if all(int(x) == 0 for x in delta3):
        return k
    cos, sin = mrope_cos_sin(inv_freq, delta3, mrope_section)
    kf = k.float()
    out = kf * cos + rotate_half(kf) * sin
    return out.to(k.dtype)


def cache_layers(cache):
    """(key_list, value_list): transformers 4.51 DynamicCache (key_cache lists) or >=4.56 (cache.layers)."""
    if hasattr(cache, "layers"):
        return [l.keys for l in cache.layers], [l.values for l in cache.layers]
    return cache.key_cache, cache.value_cache


def append_kv(cache, keys_per_layer, values_per_layer):
    for li, (k, v) in enumerate(zip(keys_per_layer, values_per_layer)):
        cache.update(k, v, li)


def slice_kv(cache, a: int, b: int):
    ks, vs = cache_layers(cache)
    return [k[:, :, a:b] for k in ks], [v[:, :, a:b] for v in vs]

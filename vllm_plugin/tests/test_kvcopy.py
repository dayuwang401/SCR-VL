"""End-to-end test of the relocation kernel on a fake paged KV cache (CPU, no vLLM).

Simulates exactly what the connector does:
  1. a 'cold prefill' writes R(p) k  into source slots
  2. a relocation copies them to destination slots, rotating by delta
  3. we compare against a cold prefill of the same tokens at p + delta
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import torch
from scr_vl_vllm.kvcopy import KVCopyOp, apply_relocations
from scr_vl_vllm.mrope import inv_freq_1d, rerotate_keys_

HEAD_DIM = 64
HEADS = 2
BLOCK = 4
NBLOCKS = 16


def cold_prefill(unrot_k, pos, inv, layout="fa"):
    """Write R(pos)k into a fresh cache, the way a prefill forward would."""
    nb = (len(pos) + BLOCK - 1) // BLOCK
    dt = unrot_k.dtype
    if layout == "fa":
        t = torch.zeros(2, NBLOCKS, BLOCK, HEADS, HEAD_DIM, dtype=dt)
    else:
        t = torch.zeros(NBLOCKS, 2, BLOCK, HEADS, HEAD_DIM, dtype=dt)
    k, v = (t[0], t[1]) if layout == "fa" else (t[:, 0], t[:, 1])
    for i, p in enumerate(pos):
        b, o = divmod(i, BLOCK)
        kk = unrot_k[i].clone()
        rerotate_keys_(kk, torch.tensor(int(p)), inv, neox=True)
        k[b, o] = kk
        v[b, o] = unrot_k[i] * 3 + 1          # distinct value pattern
    return t


def read(t, slots, layout="fa"):
    k, v = (t[0], t[1]) if layout == "fa" else (t[:, 0], t[:, 1])
    sb = torch.div(slots, BLOCK, rounding_mode="floor")
    so = slots % BLOCK
    return k[sb, so], v[sb, so]


def test_relocation_matches_cold_prefill():
    torch.manual_seed(0)
    inv = inv_freq_1d(HEAD_DIM)
    n = 16
    unrot = torch.randn(n, HEADS, HEAD_DIM)
    p_old = torch.arange(n)               # tokens 4..11 live at positions 4..11
    delta = -3                            # they move left by 3 -> positions 1..8

    src = cold_prefill(unrot, p_old, inv)
    dst = src.clone()

    span = torch.arange(4, 12)
    op = KVCopyOp(src=span, dst=span, delta=torch.full((len(span),), delta))
    moved = apply_relocations([dst], [op], inv, HEAD_DIM, neox=True, block_size=BLOCK)
    assert moved == 8, moved

    # the SAME tokens (unrot[4:12]) re-prefilled cold at p+delta = 1..8
    want = cold_prefill(unrot[4:12], torch.arange(1, 9), inv)
    ek, ev = read(dst, span), read(want, torch.arange(0, 8))
    err_k = (ek[0].float() - ev[0].float()).abs().max().item()
    err_v = (ek[1].float() - ev[1].float()).abs().max().item()
    print(f"  moved {moved} tokens; K err vs cold prefill = {err_k:.3e}, V err = {err_v:.3e}")
    assert err_k < 1e-5, err_k
    assert err_v == 0.0, err_v


def test_fp64_is_exact():
    torch.manual_seed(1)
    inv = inv_freq_1d(HEAD_DIM).double()
    n = 12
    unrot = torch.randn(n, HEADS, HEAD_DIM, dtype=torch.float64)
    pos = torch.arange(n)
    src = cold_prefill(unrot, pos, inv)
    dst = src.clone()
    span = torch.arange(2, 10)
    apply_relocations([dst], [KVCopyOp(span, span, torch.full((8,), -5, dtype=torch.long))],
                      inv, HEAD_DIM, neox=True, block_size=BLOCK)
    want = cold_prefill(unrot[2:10], torch.arange(-3, 5), inv)
    ek = read(dst, span)[0]
    ev = read(want, torch.arange(0, 8))[0]
    err = (ek - ev).abs().max().item()
    print(f"  fp64 relocation vs cold prefill = {err:.3e}")
    assert err < 1e-12, err


def test_overlapping_src_dst_is_safe():
    """Destinations may overlap sources (that is the normal case when a span slides).
    Gather is a copy, so the result must equal the pre-move content."""
    torch.manual_seed(2)
    inv = inv_freq_1d(HEAD_DIM)
    n = 16
    unrot = torch.randn(n, HEADS, HEAD_DIM)
    src = cold_prefill(unrot, torch.arange(n), inv)
    before = read(src, torch.arange(16))[0].clone()
    dst = src.clone()
    apply_relocations([dst], [KVCopyOp(torch.arange(8, 16), torch.arange(0, 8),
                                      torch.full((8,), -8, dtype=torch.long))],
                      inv, HEAD_DIM, neox=True, block_size=BLOCK)
    want = cold_prefill(unrot[8:16], torch.arange(0, 8), inv)
    err = (read(dst, torch.arange(0, 8))[0].float()
           - read(want, torch.arange(0, 8))[0].float()).abs().max().item()
    print(f"  overlapping move K err = {err:.3e}")
    assert err < 1e-5, err
    # the untouched tail keeps its old content
    err2 = (read(dst, torch.arange(8, 16))[0].float() - before[8:].float()).abs().max().item()
    assert err2 == 0.0, err2


def test_both_vllm_layouts():
    torch.manual_seed(3)
    inv = inv_freq_1d(HEAD_DIM)
    unrot = torch.randn(12, HEADS, HEAD_DIM)
    span = torch.arange(4, 12)
    ref = cold_prefill(unrot, torch.arange(12), inv, "fa")
    apply_relocations([ref], [KVCopyOp(span, span, torch.full((8,), 7, dtype=torch.long))],
                      inv, HEAD_DIM, neox=True, block_size=BLOCK)
    want = cold_prefill(unrot[4:12], torch.arange(11, 19), inv, "fa")
    e1 = (read(ref, span)[0].float() - read(want, torch.arange(0, 8))[0].float()).abs().max().item()

    fi = cold_prefill(unrot, torch.arange(12), inv, "fi")
    apply_relocations([fi], [KVCopyOp(span, span, torch.full((8,), 7, dtype=torch.long))],
                      inv, HEAD_DIM, neox=True, block_size=BLOCK)
    e2 = (read(fi, span, "fi")[0].float() - read(want, torch.arange(0, 8))[0].float()).abs().max().item()
    print(f"  FlashAttention layout err={e1:.3e}, FlashInfer layout err={e2:.3e}")
    assert e1 < 1e-5 and e2 < 1e-5


def test_multiple_layers_and_no_rotate_flag():
    torch.manual_seed(4)
    inv = inv_freq_1d(HEAD_DIM)
    unrot = torch.randn(8, HEADS, HEAD_DIM)
    layers = [cold_prefill(unrot, torch.arange(8), inv) for _ in range(3)]
    span = torch.arange(2, 6)
    apply_relocations(layers, [KVCopyOp(span, span, torch.full((4,), -2, dtype=torch.long))],
                      inv, HEAD_DIM, neox=True, block_size=BLOCK, rotate=False)
    # with rotate=False the keys must land unchanged (V-only copy path)
    err = (read(layers[0], span)[0].float()
           - read(cold_prefill(unrot, torch.arange(8), inv), span)[0].float()).abs().max().item()
    print(f"  rotate=False keeps keys unchanged (err={err:.3e}), {len(layers)} layers OK")
    assert err == 0.0


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            print(name)
            fn()
    print("\nALL PASS")

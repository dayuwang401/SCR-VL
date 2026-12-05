"""CPU, no vLLM needed. Verifies the rotation identities the whole port rests on."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import torch
from scr_vl_vllm.mrope import (
    inv_freq_1d, rerotate_keys_, build_mrope_cos_sin, mrope_rerotate_keys_, rotate_half,
)

TORCH64 = torch.float64


def rope_ref(k, pos, inv_freq, neox=True):
    """Reference: apply RoPE from scratch to unrotated keys at absolute `pos`."""
    ang = (pos[:, None].to(TORCH64) * inv_freq.double()[None, :])
    # (n, dim/2) -> (n, 1, dim/2) so it broadcasts over the heads axis of (n, H, dim)
    cos, sin = ang.cos()[:, None, :], ang.sin()[:, None, :]
    half = inv_freq.numel()
    if neox:
        x1, x2 = k[..., :half].to(TORCH64), k[..., half:].to(TORCH64)
        return torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin), dim=-1)
    x1, x2 = k[..., 0::2].to(TORCH64), k[..., 1::2].to(TORCH64)
    return torch.stack((x1 * cos - x2 * sin, x2 * cos + x1 * sin), dim=-1).flatten(-2)


def test_compose_identity():
    """R(p+Δ)k == R(Δ)R(p)k  — the identity SCR is built on."""
    torch.manual_seed(0)
    dim = 64
    inv = inv_freq_1d(dim).double()
    n = 8
    k0 = torch.randn(n, 4, dim, dtype=TORCH64)
    p = torch.randint(0, 500, (n,))
    delta = torch.randint(-200, 200, (n,))

    # from scratch at the new positions
    want = rope_ref(k0, p + delta, inv)
    # cache holds R(p)k, then rotate by delta
    got = rerotate_keys_(rope_ref(k0, p, inv).clone(), delta, inv, neox=True)
    err = (got.double() - want).abs().max().item()
    print(f"  compose identity max err = {err:.3e}")
    assert err < 1e-10, err


def test_negative_delta_roundtrip():
    """Rotating by -Δ undoes a rotation by +Δ."""
    torch.manual_seed(1)
    dim = 64
    inv = inv_freq_1d(dim).double()
    k = torch.randn(3, 2, dim, dtype=TORCH64)
    orig = k.clone()
    d = torch.tensor([37, -11, 0])
    rerotate_keys_(k, d, inv)
    rerotate_keys_(k, -d, inv)
    err = (k.double() - orig).abs().max().item()
    print(f"  roundtrip max err = {err:.3e}")
    assert err < 1e-10, err


def test_uniform_mrope_equals_1d():
    """The precondition that lets the video path use the cheap 1-D kernel:
    Δt=Δh=Δw ⇒ M-RoPE rotation == 1-D rotation."""
    torch.manual_seed(2)
    head_dim = 128                # 16+24+24 = 64 pairs = 128 dims, Qwen2.5-VL's layout
    inv = inv_freq_1d(head_dim).double()
    k = torch.randn(5, 3, head_dim, dtype=TORCH64)
    delta = 42

    as_mrope = mrope_rerotate_keys_(k.clone(), (delta, delta, delta), inv, (16, 24, 24))
    as_1d = rerotate_keys_(k.clone(), torch.tensor(delta), inv, neox=True)
    err = (as_mrope.double() - as_1d.double()).abs().max().item()
    print(f"  uniform mrope vs 1d max err = {err:.3e}")
    assert err < 1e-10, err


def test_nonuniform_differs():
    """Sanity: with non-uniform Δ the two kernels must differ (guards against a
    silently-wrong simplification)."""
    torch.manual_seed(3)
    inv = inv_freq_1d(128).double()
    k = torch.randn(4, 2, 128, dtype=TORCH64)
    a = mrope_rerotate_keys_(k.clone(), (10, 20, 30), inv, (16, 24, 24))
    b = rerotate_keys_(k.clone(), torch.tensor(10), inv, neox=True)
    diff = (a.double() - b.double()).abs().max().item()
    print(f"  non-uniform divergence = {diff:.3e} (must be large)")
    assert diff > 1e-2, diff


def test_interleaved_layout():
    torch.manual_seed(4)
    inv = inv_freq_1d(64).double()
    k0 = torch.randn(6, 2, 64, dtype=TORCH64)
    p = torch.randint(0, 300, (6,))
    d = torch.randint(-50, 50, (6,))
    want = rope_ref(k0, p + d, inv, neox=False)
    got = rerotate_keys_(rope_ref(k0, p, inv, neox=False).clone(), d, inv, neox=False)
    err = (got.double() - want).abs().max().item()
    print(f"  interleaved compose err = {err:.3e}")
    assert err < 1e-10, err


def test_tail_dims_untouched():
    """If rotary_dim < head_size (partial rotary), the tail must be preserved."""
    torch.manual_seed(5)
    inv = inv_freq_1d(64).double()
    k = torch.randn(4, 2, 80, dtype=TORCH64)
    tail = k[..., 64:].clone()
    rerotate_keys_(k, torch.tensor(13), inv, neox=True, rotary_dim=64)
    err = (k[..., 64:].double() - tail).abs().max().item()
    print(f"  tail preserved err = {err:.3e}")
    assert err == 0.0, err


def test_bf16_roundtrip_is_one_ulp():
    """What the paper claims: one bf16 step at layer 0."""
    torch.manual_seed(6)
    inv = inv_freq_1d(128)
    k0 = torch.randn(16, 8, 128, dtype=torch.float32)
    p = torch.randint(0, 2000, (16,))
    d = torch.randint(-100, 100, (16,))
    want = rope_ref(k0, p + d, inv).to(torch.bfloat16)
    got = rerotate_keys_(rope_ref(k0, p, inv).to(torch.bfloat16).clone(),
                         d, inv, neox=True)
    diff = (got.float() - want.float())
    rel_l2 = (diff.pow(2).mean().sqrt() / want.float().pow(2).mean().sqrt()).item()
    print(f"  bf16 relative L2 error = {rel_l2:.3e}  (paper claims ~3e-3, one bf16 step)")
    assert rel_l2 < 8e-3, rel_l2


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            print(name)
            fn()
    print("\nALL PASS")

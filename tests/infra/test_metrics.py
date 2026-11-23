"""CPU tests for the answer-free infra metrics (tensor math only, no model)."""
import math
from types import SimpleNamespace

import pytest
import torch

from vctx.infra import metrics as M
from vctx.kvops import mrope_cos_sin, rotate_half, shift_keys


class FakeCache:
    def __init__(self, keys, values):
        self.layers = [SimpleNamespace(keys=k, values=v) for k, v in zip(keys, values)]


def cache(n_layers=2, n_tok=8, seed=0):
    g = torch.Generator().manual_seed(seed)
    ks = [torch.randn(1, 2, n_tok, 8, generator=g) for _ in range(n_layers)]
    vs = [torch.randn(1, 2, n_tok, 8, generator=g) for _ in range(n_layers)]
    return FakeCache(ks, vs)


def test_identical_caches_have_zero_error():
    c = cache()
    e = M.kv_error(c, c, [(0, 8)])
    assert e["n_tokens"] == 8
    assert max(e["k_rel_l2"]) == 0 and max(e["v_max_abs"]) == 0


def test_error_is_restricted_to_the_given_ranges():
    a, b = cache(seed=1), cache(seed=1)
    b.layers[0].keys[:, :, 4:] += 1.0                       # only the second half differs
    assert M.kv_error(a, b, [(0, 4)])["k_rel_l2"][0] == 0
    assert M.kv_error(a, b, [(4, 8)])["k_rel_l2"][0] > 0.1
    assert M.kv_error(a, b, [])["n_tokens"] == 0


def test_rope_shift_composes():
    """The identity SCR relies on: R(p+d) k == R(d) (R(p) k)."""
    torch.manual_seed(0)
    inv = 1.0 / (10000 ** (torch.arange(0, 32, 2).float() / 32))
    sec = [4, 6, 6]
    k = torch.randn(1, 2, 5, 32)
    p, d = 7, 11
    rot = lambda x, pos: x * mrope_cos_sin(inv, (pos, pos, pos), sec)[0] + \
        rotate_half(x) * mrope_cos_sin(inv, (pos, pos, pos), sec)[1]
    direct = rot(k, p + d)
    composed = shift_keys(rot(k, p), (d, d, d), inv, sec)
    assert torch.allclose(direct, composed, atol=1e-4), (direct - composed).abs().max()


def test_dist_error():
    ref = torch.tensor([5.0, 1.0, 0.0, -1.0, -2.0])
    assert M.dist_error(ref, ref.clone(), topk=3) == {"kl": pytest.approx(0, abs=1e-6), "tv": pytest.approx(0, abs=1e-6),
                                                      "top1_same": True, "topk_overlap": 1.0, "rank_of_ref_top1": 0}
    other = torch.tensor([0.0, 1.0, 5.0, -1.0, -2.0])
    d = M.dist_error(ref, other, topk=3)
    assert d["kl"] > 1 and not d["top1_same"] and d["topk_overlap"] == 1.0
    assert d["rank_of_ref_top1"] == 2        # ref 的 top-1 在候选分布里排第 3 位（0 起算）


def test_nll_and_flops():
    lg = torch.zeros(3, 10)
    assert M.nll(lg, [0, 1, 2]) == pytest.approx(math.log(10), abs=1e-5)
    f = M.flops({"computed_tokens": 100, "attn_ctx": 1000, "vit_frames": 4},
                {"p_llm": 8e9, "p_vit": 7e8, "layers": 36, "d_model": 4096, "vit_patches_per_frame": 200})
    assert f["flops_llm"] == 2 * 8e9 * 100 + 4 * 36 * 4096 * 1000
    assert f["flops_vit"] == 2 * 7e8 * 4 * 200
    assert f["flops_total"] == f["flops_llm"] + f["flops_vit"]


def test_cost_of_splits_latency():
    c = M.cost_of({"computed_tokens": 10, "latency": 2.0, "vit_time": 0.5, "peak_mem_gb": 3.0},
                  {"p_llm": 1, "p_vit": 1, "layers": 1, "d_model": 1, "vit_patches_per_frame": 1})
    assert c["llm_latency_s"] == pytest.approx(1.5) and c["vit_s"] == 0.5 and c["peak_mem_gb"] == 3.0

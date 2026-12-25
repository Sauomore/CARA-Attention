# -*- coding: utf-8 -*-
"""Tests for CaraAttention: structure, initialisation, forward, switches, errors, gradients."""
from __future__ import annotations

import dataclasses
import math
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
TESTS = Path(__file__).resolve().parent
for p in (str(ROOT), str(TESTS)):
    if p not in sys.path:
        sys.path.insert(0, p)

from cara_attention import (  # noqa: E402
    CARA_INIT_SEED,
    CARA_INIT_STRIDE,
    CaraAttention,
    CaraCodeTable,
    CaraConfig,
    hash_to_spin,
    param_directions,
)
from _helpers import expect_raises, make_inputs, make_table  # noqa: E402

D = 64          # d_model
H = 2           # n_heads
V = 32          # vocab
B, L = 2, 8     # batch / sequence length


# --------------------------------------------------------------------------- #
# [1] structure / state_dict
# --------------------------------------------------------------------------- #
def test_default_construction_is_full_stack():
    table = make_table(V, seed=0)
    a = CaraAttention(D, H, code_table=table)
    sd = a.state_dict()
    assert set(sd.keys()) == {
        "wq.weight", "native_tau", "cara_gate", "ctx_A", "ctx_B", "ctx_gamma",
        "cara_relpos", "vo_Av", "vo_Bv", "vo_Ao", "vo_Bo",
    }
    # the code table is referenced, never registered as a submodule / duplicated in state_dict
    assert not any(k.startswith("_code_table_ref") or "hash_code" in k or "param_shadow" in k for k in sd)
    assert a._code_table_ref is table
    assert a.keys == "param" and a.vo_rank == 16 and a.alibi == "off"
    assert isinstance(a.dropout, nn.Dropout) and a.dropout.p == 0.0
    assert a.n_heads == H and a.head_dim == D // H and a.code_dim == 64

    # default constructor == CaraConfig.recommended()
    torch.manual_seed(99)
    a2 = CaraAttention(D, H, code_table=table)
    torch.manual_seed(99)
    a3 = CaraConfig().build(D, H, table)
    assert list(a2.state_dict().keys()) == list(a3.state_dict().keys())
    for k in a2.state_dict():
        assert torch.equal(a2.state_dict()[k], a3.state_dict()[k]), k


def test_legacy_config_matches_v1_layout():
    table = make_table(V, seed=0)
    legacy = CaraConfig.legacy()
    assert legacy.to_kwargs() == dict(
        keys="mix", temp=4.0, alibi="off", alibi_m0=0.30, alibi_ratio=0.65, gate=0.0,
        key_ctx=False, key_rank=8, key_gamma=0.05, relpos=False, relpos_max=256,
        relpos_init="alibi", vo_rank=0,
    )
    a = legacy.build(D, H, table)
    assert list(a.state_dict().keys()) == ["native_tau", "wq.weight"]
    assert tuple(a.wq.weight.shape) == (H * 64, D)
    assert torch.allclose(a.native_tau, torch.full((H,), 4.0))
    for name in ("cara_gate", "ctx_A", "ctx_B", "ctx_gamma", "cara_relpos", "cara_alibi_raw",
                 "cara_alibi_slopes", "vo_Av", "vo_Bv", "vo_Ao", "vo_Bo", "wk", "wv", "wo"):
        assert not hasattr(a, name), f"legacy module must not define {name}"
    for keys in ("mix", "hash", "param"):
        m = CaraAttention(D, H, code_table=table, keys=keys, temp=4.0, gate=0.0,
                          key_ctx=False, relpos=False, vo_rank=0)
        assert hasattr(m, "wq") and not hasattr(m, "wk") and not hasattr(m, "wv") and not hasattr(m, "wo")
        assert set(m.state_dict().keys()) == {"wq.weight", "native_tau"}
    s = CaraAttention(D, H, code_table=table, keys="static", temp=4.0, gate=0.0,
                      key_ctx=False, relpos=False, vo_rank=0)
    assert list(s.state_dict().keys()) == ["native_tau"] and not hasattr(s, "wq")


def test_static_ignores_key_ctx_and_keeps_other_options():
    table = make_table(V, seed=0)
    s = CaraAttention(D, H, code_table=table, keys="static", gate=0.5, key_ctx=True,
                      key_rank=4, relpos=True, relpos_max=8, relpos_init="alibi", vo_rank=4,
                      temp=6.0)
    assert set(s.state_dict().keys()) == {
        "native_tau", "cara_gate", "cara_relpos", "vo_Av", "vo_Bv", "vo_Ao", "vo_Bo"}
    for name in ("wq", "ctx_A", "ctx_B", "ctx_gamma", "wk"):
        assert not hasattr(s, name), name
    assert hasattr(s, "cara_gate") and hasattr(s, "cara_relpos") and hasattr(s, "vo_Av")
    # static + key_ctx still accepts ids wider than L (slice to last L) without the key_ctx length check
    x, ids = make_inputs(V, B, L, D, seed=23)
    wide = torch.cat([ids, ids[:, :2]], dim=1)
    s.eval()
    with torch.no_grad():
        out, cache = s(x, token_ids=wide)
    assert cache is None and tuple(out.shape) == (B, L, D) and bool(torch.isfinite(out).all())
    # static with key_rank=0 is accepted (the key_ctx rank check is skipped like the original)
    ok = CaraAttention(D, H, code_table=table, keys="static", key_ctx=True, key_rank=0,
                       gate=0.0, relpos=False, vo_rank=0)
    assert not hasattr(ok, "ctx_A")


def test_parameter_counts_match_paper_layout():
    table = CaraCodeTable(8, seed=0)
    legacy = CaraAttention(512, 8, code_table=table, **CaraConfig.legacy().to_kwargs())
    assert sum(p.numel() for p in legacy.parameters()) == 262_152          # 512*512 + 8
    full = CaraAttention(512, 8, code_table=table)                        # defaults: relpos_max=256, rank 8/16
    parts = {n: p.numel() for n, p in full.named_parameters()}
    assert parts == {
        "wq.weight": 262_144, "native_tau": 8, "cara_gate": 8,
        "ctx_A": 4_096, "ctx_B": 4_096, "ctx_gamma": 8,
        "cara_relpos": 2_048,
        "vo_Av": 8_192, "vo_Bv": 8_192, "vo_Ao": 8_192, "vo_Bo": 8_192,
    }
    assert sum(parts.values()) == 305_176
    mha_per_layer = 4 * 512 * 512
    assert 8 * (mha_per_layer - sum(parts.values())) == 5_947_200       # 5.95M fewer over 8 layers
    static = CaraAttention(512, 8, code_table=table, keys="static", gate=0.0, key_ctx=True,
                           relpos=False, vo_rank=0)
    assert sum(p.numel() for p in static.parameters()) == 8              # only native_tau


# --------------------------------------------------------------------------- #
# [2] initialisation / RNG
# --------------------------------------------------------------------------- #
def test_local_rng_streams_do_not_touch_global_rng():
    table = make_table(V, seed=1)
    torch.manual_seed(123)
    full = CaraAttention(D, H, code_table=table, key_rank=4, vo_rank=4, relpos_max=16, layer_idx=3)
    after_full = torch.randn(5)
    torch.manual_seed(123)
    legacy = CaraAttention(D, H, code_table=table, **CaraConfig.legacy().to_kwargs(), layer_idx=3)
    after_legacy = torch.randn(5)
    assert torch.equal(full.wq.weight, legacy.wq.weight)
    assert torch.equal(after_full, after_legacy), "local generators must not consume the global RNG"

    li = 3

    def local(kind: int) -> torch.Generator:
        g = torch.Generator(device="cpu")
        g.manual_seed(CARA_INIT_SEED + li * CARA_INIT_STRIDE + kind)
        return g

    assert torch.equal(full.ctx_A.detach(), torch.randn(4, D, generator=local(1)) / math.sqrt(D))
    assert torch.equal(full.ctx_B.detach(), torch.randn(H, 4, 64, generator=local(2)) / math.sqrt(4))
    assert torch.equal(full.vo_Av.detach(), torch.randn(4, D, generator=local(3)) / math.sqrt(D))
    assert torch.equal(full.vo_Ao.detach(), torch.randn(4, D, generator=local(4)) / math.sqrt(D))
    # different layer stream -> different values; ctx_A vs ctx_B differ too
    other = CaraAttention(D, H, code_table=table, key_rank=4, vo_rank=4, relpos_max=16, layer_idx=4)
    assert not torch.equal(full.ctx_A, other.ctx_A)
    assert not torch.equal(full.ctx_A, full.ctx_B)


def test_initial_values_parameters():
    table = make_table(V, seed=0)
    a = CaraAttention(D, H, code_table=table, temp=6.5, gate=0.25, key_rank=4, key_gamma=0.07,
                      relpos_max=12, relpos_init="alibi", vo_rank=4)
    assert torch.allclose(a.native_tau, torch.full((H,), 6.5))
    assert torch.allclose(a.cara_gate, torch.full((H,), 0.25))
    assert torch.allclose(a.ctx_gamma, torch.full((H,), 0.07))
    assert tuple(a.ctx_A.shape) == (4, D) and tuple(a.ctx_B.shape) == (H, 4, 64)
    assert tuple(a.vo_Av.shape) == (4, D) and tuple(a.vo_Ao.shape) == (4, D)
    assert torch.equal(a.vo_Bv, torch.zeros(H, D // H, 4)) and torch.equal(a.vo_Bo, torch.zeros(D, 4))
    # relpos init = -(m0 * ratio^h) * d, computed in float64 then cast to float32
    m = 0.30 * (0.65 ** torch.arange(H, dtype=torch.float64))
    dist = torch.arange(12, dtype=torch.float64)
    expected = (-(m[:, None] * dist[None, :])).to(torch.float32)
    assert torch.equal(a.cara_relpos, expected)
    assert torch.equal(a.cara_relpos[:, 0], torch.zeros(H)) and bool((a.cara_relpos[:, 1:] < 0).all())
    assert float(a.cara_relpos[:, 1].mean()) == float(-m.to(torch.float32).mean())
    z = CaraAttention(D, H, code_table=table, relpos=True, relpos_max=10, relpos_init="zero",
                      gate=0.0, key_ctx=False, vo_rank=0)
    assert torch.equal(z.cara_relpos, torch.zeros(H, 10))


def test_alibi_fixed_buffer_and_learned_init():
    table = make_table(V, seed=0)
    m = 0.30 * (0.65 ** torch.arange(H, dtype=torch.float64))
    fixed = CaraAttention(D, H, code_table=table, keys="param", temp=8.0, alibi="fixed", gate=0.0,
                          key_ctx=False, relpos=False, vo_rank=0, alibi_m0=0.30, alibi_ratio=0.65)
    slopes = dict(fixed.named_buffers())["cara_alibi_slopes"]
    assert "cara_alibi_slopes" not in fixed.state_dict()               # non-persistent
    assert "cara_alibi_slopes" not in dict(fixed.named_parameters())
    assert torch.equal(slopes, m.to(torch.float32))
    assert not hasattr(fixed, "cara_alibi_raw")

    learned = CaraAttention(D, H, code_table=table, keys="param", temp=8.0, alibi="learned", gate=0.0,
                            key_ctx=False, relpos=False, vo_rank=0, alibi_m0=0.30, alibi_ratio=0.65)
    assert "cara_alibi_raw" in dict(learned.named_parameters())
    assert "cara_alibi_raw" in learned.state_dict()
    assert not hasattr(learned, "cara_alibi_slopes")
    got = F.softplus(learned.cara_alibi_raw).double()
    assert float((got - m).abs().max()) < 1e-6

    zero = CaraAttention(D, H, code_table=table, alibi="learned", alibi_m0=0.0, gate=0.0,
                         key_ctx=False, relpos=False, vo_rank=0)
    assert bool(torch.isfinite(zero.cara_alibi_raw).all())
    assert float(F.softplus(zero.cara_alibi_raw).max()) < 1e-6         # clamp_min(1e-8)


def test_relpos_alibi_init_equals_fixed_alibi_forward():
    table = make_table(V, seed=0)
    x, ids = make_inputs(V, B, L, D, seed=5)
    kw = dict(keys="param", temp=8.0, gate=0.0, key_ctx=False, vo_rank=0)
    torch.manual_seed(5)
    a = CaraAttention(D, H, code_table=table, alibi="fixed", relpos=False, **kw)
    torch.manual_seed(5)
    b = CaraAttention(D, H, code_table=table, alibi="off", relpos=True, relpos_max=32,
                      relpos_init="alibi", **kw)
    assert torch.equal(a.wq.weight, b.wq.weight) and torch.equal(a.native_tau, b.native_tau)
    a.eval(); b.eval()
    with torch.no_grad():
        oa, _ = a(x, token_ids=ids)
        ob, _ = b(x, token_ids=ids)
    assert float((oa - ob).abs().max()) < 1e-5, float((oa - ob).abs().max())

    # When both are enabled, both terms are added (output differs from a single bias).
    c = CaraAttention(D, H, code_table=table, alibi="fixed", relpos=True, relpos_max=32,
                      relpos_init="alibi", **kw)
    with torch.no_grad():
        c.wq.weight.copy_(a.wq.weight); c.native_tau.copy_(a.native_tau)
    c.eval()
    with torch.no_grad():
        oc, _ = c(x, token_ids=ids)
    assert bool(torch.isfinite(oc).all()) and float((oa - oc).abs().max()) > 1e-3

    # Distances beyond rel_max are clamped, not an error.
    d = CaraAttention(D, H, code_table=table, alibi="off", relpos=True, relpos_max=4,
                      relpos_init="alibi", **kw)
    d.eval()
    with torch.no_grad():
        od, _ = d(x, token_ids=ids)
    assert bool(torch.isfinite(od).all()) and tuple(od.shape) == (B, L, D)


# --------------------------------------------------------------------------- #
# [3] forward semantics
# --------------------------------------------------------------------------- #
def test_forward_returns_tuple_with_none_cache():
    table = make_table(V, seed=0)
    x, ids = make_inputs(V, B, L, D, seed=3)
    a = CaraAttention(D, H, code_table=table, relpos_max=16)
    a.eval()
    with torch.no_grad():
        out, cache = a(x, token_ids=ids)
        out2, cache2 = a(x, token_ids=ids, return_cache=True)
        out3 = a(x, token_ids=ids)[0]
    assert tuple(out.shape) == (B, L, D) and cache is None and cache2 is None
    assert torch.equal(out, out2) and torch.equal(out, out3)
    assert bool(torch.isfinite(out).all())


@torch.no_grad()
def _manual_attention(attn: CaraAttention, x: torch.Tensor, ids: torch.Tensor, keys: str):
    """Per-head manual attention weights/values for the legacy (v1) configuration."""
    hb, pfu = attn._cara_codes(ids)
    Bn, Ln, _ = x.shape
    Hn = attn.n_heads
    outs = []
    for h in range(Hn):
        if keys == "hash":
            is_hash = True
        elif keys == "param":
            is_hash = False
        else:
            is_hash = h < Hn // 2
        k = hb / 8.0 if is_hash else pfu
        if keys == "static":
            q = k
        else:
            q = F.normalize(attn.wq(x).view(Bn, Ln, Hn, 64).transpose(1, 2), dim=-1, eps=1e-8)[:, h]
        cos = torch.matmul(q, k.transpose(-2, -1))
        lg = cos * attn.native_tau[h]
        qi = torch.arange(Ln).unsqueeze(1)
        ki = torch.arange(Ln).unsqueeze(0)
        lg = lg.masked_fill((ki > qi).unsqueeze(0), float("-inf"))
        att = torch.nan_to_num(F.softmax(lg, dim=-1), nan=0.0)
        v = x.view(Bn, Ln, Hn, attn.head_dim).transpose(1, 2)[:, h]
        outs.append(att @ v)
    return torch.stack(outs, dim=1).transpose(1, 2).reshape(Bn, Ln, -1)


def test_manual_attention_legacy_all_key_modes():
    table = make_table(V, seed=0)
    x, ids = make_inputs(V, B, 6, D, seed=11)
    for keys in ("mix", "param", "hash", "static"):
        a = CaraAttention(D, H, code_table=table, keys=keys, temp=8.0, gate=0.0, key_ctx=False,
                          relpos=False, vo_rank=0)
        a.eval()
        with torch.no_grad():
            out, _ = a(x, token_ids=ids)
            expected = _manual_attention(a, x, ids, keys)
        worst = float((out - expected).abs().max())
        assert worst < 1e-5, (keys, worst)


def test_cara_codes_consistency():
    table = make_table(V, seed=4)
    a = CaraAttention(D, H, code_table=table, relpos_max=16)
    ids = torch.tensor([[0, 1, 2, 3], [3, 2, 1, 0]])
    hb, pfu = a._cara_codes(ids)
    assert tuple(hb.shape) == (2, 4, 64) and tuple(pfu.shape) == (2, 4, 64)
    assert set(hb.unique().tolist()) == {-1.0, 1.0}
    assert torch.equal(hb, hash_to_spin(table.hash_code)[ids])
    assert torch.equal(pfu, param_directions(table.param_shadow)[ids])
    assert float((pfu.norm(dim=-1) - 1).abs().max()) < 1e-5
    hb1, pfu1 = a._cara_codes(torch.tensor([0, 1, 2, 3]))
    assert tuple(hb1.shape) == (4, 64) and tuple(pfu1.shape) == (4, 64)
    assert torch.equal(hb1, hb[0]) and torch.equal(pfu1, pfu[0])


def test_causal_masking_full_stack():
    table = make_table(V, seed=2)
    x, ids = make_inputs(V, B, L, D, seed=5)
    a = CaraAttention(D, H, code_table=table, relpos_max=16, key_rank=4, vo_rank=4)
    a.eval()
    with torch.no_grad():
        o1, _ = a(x, token_ids=ids)
    x2 = x.clone(); ids2 = ids.clone()
    x2[:, -1] += 3.0
    ids2[:, -1] = (ids2[:, -1] + 1) % V
    with torch.no_grad():
        o2, _ = a(x2, token_ids=ids2)
    assert float((o1[:, :-1] - o2[:, :-1]).abs().max()) < 1e-6
    assert float((o1[:, -1] - o2[:, -1]).abs().max()) > 1e-4       # the last position does depend on its input


def test_gate_scales_output():
    table = make_table(V, seed=0)
    x, ids = make_inputs(V, B, L, D, seed=9)
    kw = dict(keys="param", temp=8.0, key_ctx=False, relpos=False, vo_rank=0, alibi="off")
    torch.manual_seed(21)
    a = CaraAttention(D, H, code_table=table, gate=0.0, **kw)
    torch.manual_seed(21)
    b = CaraAttention(D, H, code_table=table, gate=0.5, **kw)
    assert not hasattr(a, "cara_gate") and hasattr(b, "cara_gate")
    assert torch.equal(a.wq.weight, b.wq.weight)
    a.eval(); b.eval()
    with torch.no_grad():
        oa, _ = a(x, token_ids=ids)
        ob, _ = b(x, token_ids=ids)
    assert float((ob - 0.5 * oa).abs().max()) < 1e-6


def test_vo_adapters_zero_init_is_identity_and_trainable():
    table = make_table(V, seed=0); table.param_shadow.grad = None
    x, ids = make_inputs(V, B, L, D, seed=17)
    kw = dict(keys="param", temp=8.0, gate=0.1, key_ctx=True, key_rank=4, relpos=True,
              relpos_max=16, relpos_init="alibi")
    torch.manual_seed(31)
    a = CaraAttention(D, H, code_table=table, vo_rank=4, **kw)
    torch.manual_seed(31)
    b = CaraAttention(D, H, code_table=table, vo_rank=0, **kw)
    assert torch.equal(a.wq.weight, b.wq.weight)
    a.eval(); b.eval()
    with torch.no_grad():
        oa, _ = a(x, token_ids=ids)
        ob, _ = b(x, token_ids=ids)
    assert float((oa - ob).abs().max()) == 0.0, "zero-init V/O adapters must be an exact identity at init"

    a.train()
    with torch.no_grad():
        a.vo_Bv.normal_(0, 0.05)
        a.vo_Bo.normal_(0, 0.05)
    oa2, _ = a(x, token_ids=ids)
    assert float((oa2.detach() - ob).abs().max()) > 1e-4
    a.zero_grad(set_to_none=True)
    oa2.square().mean().backward()
    for name in ("vo_Av", "vo_Bv", "vo_Ao", "vo_Bo", "wq.weight", "native_tau", "cara_gate", "cara_relpos"):
        g = dict(a.named_parameters())[name].grad
        assert g is not None and bool(torch.isfinite(g).all()) and float(g.abs().sum()) > 0, name


def test_key_ctx_zero_gamma_matches_disabled_and_is_trainable():
    table = make_table(V, seed=0); table.param_shadow.grad = None
    x, ids = make_inputs(V, B, L, D, seed=19)
    kw = dict(keys="param", temp=8.0, gate=0.1, key_rank=4, key_gamma=0.0, relpos=True,
              relpos_max=16, vo_rank=0)
    torch.manual_seed(41)
    a = CaraAttention(D, H, code_table=table, key_ctx=True, **kw)
    torch.manual_seed(41)
    b = CaraAttention(D, H, code_table=table, key_ctx=False, **kw)
    assert torch.equal(a.wq.weight, b.wq.weight)
    a.eval(); b.eval()
    with torch.no_grad():
        oa, _ = a(x, token_ids=ids)
        ob, _ = b(x, token_ids=ids)
    assert float((oa - ob).abs().max()) < 1e-6, "ctx_gamma=0 must reproduce key_ctx=False"
    a.train()
    a.ctx_gamma.data.fill_(0.2)
    oa2, _ = a(x, token_ids=ids)
    assert float((oa2.detach() - ob).abs().max()) > 1e-3
    a.zero_grad(set_to_none=True)
    oa2.square().mean().backward()
    for name in ("ctx_A", "ctx_B", "ctx_gamma"):
        g = dict(a.named_parameters())[name].grad
        assert g is not None and bool(torch.isfinite(g).all()) and float(g.abs().sum()) > 0, name


def test_input_validation_and_key_ctx_length():
    table = make_table(V, seed=0)
    x, ids = make_inputs(V, B, L, D, seed=23)
    a = CaraAttention(D, H, code_table=table, relpos_max=16, key_rank=4, vo_rank=4)
    a.eval()
    expect_raises(RuntimeError,
                  lambda: a(x, token_ids=ids, kv_cache={"k": torch.zeros(1), "v": torch.zeros(1)}),
                  "KV cache")
    expect_raises(AssertionError, lambda: a(x, token_ids=None), "需要 token_ids")
    Ln = ids.shape[1]
    expect_raises(ValueError, lambda: a(x, token_ids=ids[:, :-1]),
                  ["CARA key_ctx", f"长度 {Ln - 1} 与 L {Ln}"])
    expect_raises(ValueError, lambda: a(x, token_ids=torch.cat([ids, ids[:, :1]], dim=1)),
                  ["CARA key_ctx", f"长度 {Ln + 1} 与 L {Ln}"])
    expect_raises(AssertionError, lambda: a(x), "需要 token_ids")

    # key_ctx=False: wider ids are accepted and the last L ids are used (legacy behaviour)
    b = CaraAttention(D, H, code_table=table, key_ctx=False, relpos_max=16, vo_rank=4)
    b.eval()
    wide = torch.cat([ids, ids[:, :2]], dim=1)
    with torch.no_grad():
        ow, _ = b(x, token_ids=wide)
        os, _ = b(x, token_ids=wide[:, -Ln:])
    assert torch.equal(ow, os)


# --------------------------------------------------------------------------- #
# [4] configuration errors / config object / key-prefix reload / gradients
# --------------------------------------------------------------------------- #
def test_invalid_configuration_errors():
    table = make_table(V, seed=0)
    expect_raises(ValueError, lambda: CaraAttention(D, H, code_table=table, keys="bogus"),
                  ["ATTN_CARA_KEYS", "bogus"])
    expect_raises(ValueError, lambda: CaraAttention(D, H, code_table=table, alibi="bogus"),
                  ["ATTN_CARA_ALIBI", "bogus"])
    expect_raises(ValueError, lambda: CaraAttention(D, H, code_table=table, relpos=True, relpos_init="bogus"),
                  ["ATTN_CARA_RELPOS_INIT", "bogus"])
    expect_raises(ValueError, lambda: CaraAttention(D, H, code_table=table, key_ctx=True, key_rank=0),
                  ["ATTN_CARA_KEY_RANK", "0"])
    expect_raises(ValueError, lambda: CaraAttention(D, H, code_table=table, relpos=True, relpos_max=0),
                  ["ATTN_CARA_RELPOS_MAX", "0"])
    expect_raises(ValueError, lambda: CaraAttention(D, H, code_table=table, vo_rank=-1),
                  ["VO_RANK", "-1"])
    expect_raises(ValueError, lambda: CaraAttention(D, H, code_table=None), "code_table")
    expect_raises(ValueError, lambda: CaraAttention(63, H, code_table=table), "n_heads")
    expect_raises(ValueError, lambda: CaraAttention(D, H, code_table=table, code_dim=32), "64")

    class BadTable:
        def __init__(self):
            self.hash_code = torch.zeros(8, dtype=torch.int64)
            self.param_shadow = torch.zeros(8, 32)

    bad = CaraAttention(D, H, code_table=BadTable())
    x, ids = make_inputs(8, 2, 4, D, seed=1)
    expect_raises(ValueError, lambda: bad(x, token_ids=ids), ["64", "32"])


def test_cara_config_immutable_and_kwargs():
    cfg = CaraConfig()
    kw = cfg.to_kwargs()
    assert kw["keys"] == "param" and kw["temp"] == 8.0 and kw["gate"] == 0.1
    assert kw["key_ctx"] is True and kw["relpos"] is True and kw["vo_rank"] == 16
    assert cfg == CaraConfig.recommended()
    try:
        cfg.temp = 1.0  # type: ignore[misc]
    except dataclasses.FrozenInstanceError:
        pass
    else:
        raise AssertionError("CaraConfig must be frozen")
    legacy = CaraConfig.legacy()
    assert legacy.keys == "mix" and legacy.temp == 4.0 and legacy.gate == 0.0
    assert legacy.key_ctx is False and legacy.relpos is False and legacy.vo_rank == 0
    custom = CaraConfig(keys="hash", temp=6.0, alibi="fixed", relpos_init="zero", vo_rank=0)
    assert custom.to_kwargs()["keys"] == "hash" and custom.to_kwargs()["alibi"] == "fixed"


def test_state_dict_prefix_and_strict_reload():
    table = make_table(V, seed=0)

    class Holder(nn.Module):
        def __init__(self, seed: int):
            super().__init__()
            torch.manual_seed(seed)
            self.attn = CaraAttention(D, H, code_table=table, relpos_max=16, key_rank=4, vo_rank=4)

    m1 = Holder(1)
    m2 = Holder(2)
    sd = m1.state_dict()
    keys = list(sd.keys())
    assert all(k.startswith("attn.") for k in keys)
    for k in ("attn.wq.weight", "attn.native_tau", "attn.cara_gate", "attn.ctx_A", "attn.ctx_B",
              "attn.ctx_gamma", "attn.cara_relpos", "attn.vo_Av", "attn.vo_Bv", "attn.vo_Ao", "attn.vo_Bo"):
        assert k in keys, k
    assert not any("hash_code" in k or "param_shadow" in k for k in keys)
    res = m2.load_state_dict(sd, strict=True)
    assert not res.missing_keys and not res.unexpected_keys
    x, ids = make_inputs(V, B, L, D, seed=3)
    m1.eval(); m2.eval()
    with torch.no_grad():
        o1, _ = m1.attn(x, token_ids=ids)
        o2, _ = m2.attn(x, token_ids=ids)
    assert torch.equal(o1, o2)


def test_full_stack_backward_gradients_all_parameters():
    table = make_table(V, seed=6)
    table.param_shadow.grad = None
    a = CaraAttention(D, H, code_table=table, relpos_max=16, key_rank=4, vo_rank=4)
    a.train()
    with torch.no_grad():
        a.vo_Bv.normal_(0, 0.03)
        a.vo_Bo.normal_(0, 0.03)
    x, ids = make_inputs(V, B, L, D, seed=77)
    out, _ = a(x, token_ids=ids)
    out.square().mean().backward()
    expected = {"wq.weight", "native_tau", "cara_gate", "ctx_A", "ctx_B", "ctx_gamma",
                "cara_relpos", "vo_Av", "vo_Bv", "vo_Ao", "vo_Bo"}
    params = dict(a.named_parameters())
    assert set(params.keys()) == expected
    for name in sorted(expected):
        g = params[name].grad
        assert g is not None and bool(torch.isfinite(g).all()) and float(g.abs().sum()) > 0, f"missing/zero grad: {name}"
    assert table.param_shadow.grad is not None
    assert bool(torch.isfinite(table.param_shadow.grad).all())
    assert float(table.param_shadow.grad.abs().sum()) > 0
    assert a._code_table_ref is table

# -*- coding: utf-8 -*-
"""Tests for token codes: bit ↔ spin convention, Hamming identity, 64-bit edge cases."""
from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
TESTS = Path(__file__).resolve().parent
for p in (str(ROOT), str(TESTS)):
    if p not in sys.path:
        sys.path.insert(0, p)

from cara_attention import CODE_DIM, CaraCodeTable, hash_to_spin, param_directions  # noqa: E402
from _helpers import expect_raises  # noqa: E402

MASK64 = (1 << 64) - 1


def _bits_of(v: int, n: int = 64):
    return [(v >> k) & 1 for k in range(n)]


def test_hash_to_spin_shape_and_values():
    codes = torch.tensor([0, 1, -1, 7, -(1 << 63), (1 << 63) - 1], dtype=torch.int64)
    sp = hash_to_spin(codes)
    assert tuple(sp.shape) == (6, CODE_DIM) == (6, 64)
    assert sp.dtype == torch.float32
    assert set(sp.unique().tolist()) == {-1.0, 1.0}
    # n-d input: shape prefix is preserved
    sp3 = hash_to_spin(torch.zeros(2, 3, dtype=torch.int64))
    assert tuple(sp3.shape) == (2, 3, 64) and bool((sp3 == -1).all())


def test_known_patterns_and_sign_bit():
    codes = torch.tensor([
        0,                              # all bits 0 -> all −1
        -1,                             # two's complement all ones -> all +1
        0x5555555555555555,             # even bits set
        -0x5555555555555556,            # 0xAAAA...: odd bits set
        1,                              # only bit 0
        -(1 << 63),                     # only the sign bit (bit 63)
        (1 << 63) - 1,                  # all bits except bit 63
    ], dtype=torch.int64)
    sp = hash_to_spin(codes)
    mask = MASK64
    for i, v in enumerate(codes.tolist()):
        b = _bits_of(int(v) & mask)
        expected = [2.0 * x - 1.0 for x in b]
        assert sp[i].tolist() == expected, f"code {i} ({v}) mismatch"
    assert bool((sp[0] == -1).all()) and bool((sp[1] == 1).all())
    # 0x5555... has bit k = 1 iff k even
    assert sp[2, 0::2].tolist() == [1.0] * 32 and sp[2, 1::2].tolist() == [-1.0] * 32
    assert sp[3, 0::2].tolist() == [-1.0] * 32 and sp[3, 1::2].tolist() == [1.0] * 32
    # sign bit = bit 63 (LSB first)
    assert sp[4, 0].item() == 1.0 and sp[4, 1:].sum().item() == -63.0
    assert sp[5, 63].item() == 1.0 and sp[5, :63].sum().item() == -63.0
    assert sp[6, 63].item() == -1.0 and sp[6, :63].sum().item() == 63.0


def test_hamming_identity_including_sign_bit():
    g = torch.Generator().manual_seed(12345)
    hi = torch.randint(0, 1 << 32, (24,), generator=g, dtype=torch.int64)
    lo = torch.randint(0, 1 << 32, (24,), generator=g, dtype=torch.int64)
    codes = (hi << 32) | lo                      # full 64-bit patterns, high bit varies
    assert bool((codes < 0).any()) and bool((codes >= 0).any()), "test needs both signs"
    sp = hash_to_spin(codes)
    dots = sp @ sp.T
    for i in range(len(codes)):
        ui = int(codes[i].item()) & MASK64
        for j in range(len(codes)):
            uj = int(codes[j].item()) & MASK64
            d_h = bin(ui ^ uj).count("1")
            assert abs(float(dots[i, j]) - (64 - 2 * d_h)) < 1e-4, (i, j, float(dots[i, j]), d_h)
    assert bool((dots.diagonal() == 64).all())


def test_raw_bits_are_not_spins():
    # 0/1 raw bits vs ±1 spins: all-zero vs all-one token gives 0 vs −64.
    sp = hash_to_spin(torch.tensor([0, -1], dtype=torch.int64))
    bits = (sp + 1.0) / 2.0
    assert float((bits[0] * bits[1]).sum()) == 0.0
    assert float((sp[0] * sp[1]).sum()) == -64.0
    assert set(bits.unique().tolist()) == {0.0, 1.0}


def test_low_bits_selection():
    codes = torch.tensor([0, -1, 0x123456789ABCDEF0], dtype=torch.int64)
    sp8 = hash_to_spin(codes, bits=8)
    assert tuple(sp8.shape) == (3, 8)
    full = hash_to_spin(codes, bits=64)
    assert torch.equal(sp8, full[:, :8])
    # bits above the selection do not matter
    a = torch.tensor([0x01], dtype=torch.int64)
    b = torch.tensor([0x7F01], dtype=torch.int64)       # same low 8 bits, extra high bits
    assert torch.equal(hash_to_spin(a, bits=8), hash_to_spin(b, bits=8))


def test_param_directions_unit_norm_and_eps():
    g = torch.Generator().manual_seed(3)
    p = torch.randn(16, 64, generator=g)
    p[5] = 0.0                                  # zero row stays zero (eps protected)
    d = param_directions(p)
    assert d.dtype == torch.float32 and tuple(d.shape) == (16, 64)
    norms = d.norm(dim=-1)
    assert float((norms[:5] - 1.0).abs().max()) < 1e-5
    assert float((norms[6:] - 1.0).abs().max()) < 1e-5
    assert float(norms[5]) == 0.0
    ref = F.normalize(p.float(), dim=-1, eps=1e-8)
    assert torch.equal(d, ref)


def test_cara_code_table_defaults_and_determinism():
    t = CaraCodeTable(64, seed=7)
    assert t.vocab_size == 64 and t.code_dim == 64
    assert t.hash_code.dtype == torch.int64 and tuple(t.hash_code.shape) == (64,)
    assert t.param_shadow.shape == (64, 64) and t.param_shadow.requires_grad
    assert set(t.state_dict().keys()) == {"hash_code", "param_shadow"}
    t2 = CaraCodeTable(64, seed=7)
    assert torch.equal(t.hash_code, t2.hash_code) and torch.equal(t.param_shadow, t2.param_shadow)
    t3 = CaraCodeTable(64, seed=8)
    assert not torch.equal(t.hash_code, t3.hash_code)
    # param_shadow init ~ N(0, 0.02): reasonable scale, not all zero
    assert 0.005 < float(t.param_shadow.std()) < 0.06
    assert bool((t.param_shadow != 0).any())


def test_cara_code_table_uses_all_64_bits():
    t = CaraCodeTable(256, seed=0)
    bits = torch.stack([(t.hash_code >> k) & 1 for k in range(64)], dim=-1)
    # every bit position varies across the 256 tokens, including the sign bit
    counts = bits.sum(dim=0)
    assert bool(((counts > 0) & (counts < 256)).all()), f"constant bit positions: {(counts == 0) | (counts == 256)}"
    assert bool((t.hash_code < 0).any()) and bool((t.hash_code >= 0).any())
    # the top half is not always zero (would indicate a 32-bit-only generator)
    assert int(((t.hash_code >> 32) & 0xFFFFFFFF).ne(0).sum()) > 200


def test_set_hash_codes_and_validation():
    t = CaraCodeTable(8, seed=0)
    new = torch.tensor([0, -1, 1, -(1 << 63), (1 << 63) - 1, 5, -5, 1234567890123456789], dtype=torch.int64)
    t.set_hash_codes(new)
    assert torch.equal(t.hash_code, new)
    expect_raises(ValueError, lambda: t.set_hash_codes(torch.zeros(7, dtype=torch.int64)))
    assert "hash_code" in t.extra_repr() or "vocab_size=8" in t.extra_repr()

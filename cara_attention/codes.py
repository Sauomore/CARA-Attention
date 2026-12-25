# -*- coding: utf-8 -*-
"""Token codes and code-space conversions for CARA.

Storage / semantics
-------------------
* A **hash code** is an integer (int64, any 64-bit pattern) whose low 64 bits
  are the binary code ``b_0 .. b_63`` (LSB first).  Following the project-wide
  convention, bits are converted with ``s = 2b − 1`` (bit 1 → +1, bit 0 → −1)
  before entering any inner product:

      ⟨s_a, s_b⟩ = 64 − 2 · d_H(a, b)

  Never mix raw ``{0, 1}`` bits with ``{−1, +1}`` spins in one dot product.

* A **param code** is a continuous per-token direction ``param_shadow[t] ∈ R^64``
  (L2-normalized when used as a key).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

CODE_DIM = 64


def hash_to_spin(hash_code: torch.Tensor, bits: int = CODE_DIM) -> torch.Tensor:
    """Convert integer hash codes into ±1 spin vectors via ``s = 2b − 1``.

    Args:
        hash_code: int64 tensor of arbitrary shape.
        bits: number of low bits to use (default 64).

    Returns:
        float tensor with shape ``hash_code.shape + (bits,)`` with values ±1.
    """
    shifts = torch.arange(bits, device=hash_code.device)
    bit = (hash_code.unsqueeze(-1) >> shifts) & 1
    return bit.float() * 2.0 - 1.0


def param_directions(param_shadow: torch.Tensor) -> torch.Tensor:
    """L2-normalize the per-token continuous code directions (float32)."""
    return F.normalize(param_shadow.float(), dim=-1, eps=1e-8)


class CaraCodeTable(nn.Module):
    """Minimal token code table for standalone use of :class:`CaraAttention`.

    The table holds two buffers/parameters, both indexed by token id:

    ``hash_code`` : int64 buffer ``(V,)``
        Full 64-bit hash codes (may be negative as signed int64; the low 64
        bits are the binary code).  Frozen.  Use :meth:`hash_to_spin` or
        ``hash_to_spin(table.hash_code)`` to obtain ±1 spin vectors.
    ``param_shadow`` : float Parameter ``(V, 64)``
        Continuous per-token code directions; L2-normalized on use.

    A trained table can be injected with ``table.hash_code.copy_(codes)`` and
    ``table.param_shadow.data.copy_(directions)``.  In Cabinet-BNN the code
    table is the shared ``WeightCodeTable`` (same two attributes).
    """

    def __init__(self, vocab_size: int, code_dim: int = CODE_DIM, *, seed: int | None = 0):
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.code_dim = int(code_dim)
        g = torch.Generator(device="cpu")
        if seed is not None:
            g.manual_seed(int(seed))
        # Full 64-bit patterns: combine two 32-bit halves into an int64 word
        # (the high half may set the sign bit; bit extraction still works on
        # the two's-complement representation).
        hi = torch.randint(0, 1 << 32, (self.vocab_size,), generator=g, dtype=torch.int64)
        lo = torch.randint(0, 1 << 32, (self.vocab_size,), generator=g, dtype=torch.int64)
        self.register_buffer("hash_code", (hi << 32) | lo)
        self.param_shadow = nn.Parameter(
            torch.randn(self.vocab_size, self.code_dim, generator=g) * 0.02)

    @torch.no_grad()
    def set_hash_codes(self, hash_code: torch.Tensor) -> None:
        """Replace the hash codes in-place (int64, any 64-bit pattern allowed)."""
        hc = torch.as_tensor(hash_code, dtype=torch.int64)
        if hc.shape != self.hash_code.shape:
            raise ValueError(f"expected shape {tuple(self.hash_code.shape)}, got {tuple(hc.shape)}")
        self.hash_code.copy_(hc)

    def extra_repr(self) -> str:
        return f"vocab_size={self.vocab_size}, code_dim={self.code_dim}"

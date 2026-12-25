# -*- coding: utf-8 -*-
"""Configuration object for :class:`cara_attention.CaraAttention`."""
from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class CaraConfig:
    """All CARA switches in one immutable object.

    Defaults are the **full-stack / recommended** configuration used in the
    reported experiments (keys="param", temp=8.0, gate=0.1, context keys,
    learnable relative-position bias, V/O adapters rank 16, no ALiBi).

    Use :meth:`legacy` for the original Cabinet-BNN module-global defaults
    (keys="mix", temp=4.0, every optional module off) — identical to the
    original CARA (v1) architecture.
    """

    keys: str = "param"
    temp: float = 8.0
    alibi: str = "off"
    alibi_m0: float = 0.30
    alibi_ratio: float = 0.65
    gate: float = 0.1
    key_ctx: bool = True
    key_rank: int = 8
    key_gamma: float = 0.05
    relpos: bool = True
    relpos_max: int = 256
    relpos_init: str = "alibi"
    vo_rank: int = 16

    @classmethod
    def recommended(cls) -> "CaraConfig":
        """Full stack (same as default constructor)."""
        return cls()

    @classmethod
    def legacy(cls) -> "CaraConfig":
        """Original CARA v1 defaults (keys="mix", temp=4.0, all optional modules off)."""
        return cls(keys="mix", temp=4.0, alibi="off", gate=0.0, key_ctx=False, relpos=False, vo_rank=0)

    def to_kwargs(self) -> dict:
        return asdict(self)

    def build(self, d_model: int, n_heads: int, code_table, dropout: float = 0.0,
              layer_idx: int = 0):
        from .attention import CaraAttention
        return CaraAttention(d_model, n_heads, code_table=code_table, dropout=dropout,
                             layer_idx=layer_idx, **self.to_kwargs())

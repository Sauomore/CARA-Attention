# -*- coding: utf-8 -*-
"""CARA — Code-Addressed Retrieval Attention (standalone reference implementation).

CARA replaces the query/key projections of standard multi-head attention with a
cosine retrieval in **token-code space**:

    q_{h,i} = normalize(W_Q x_i)               # per head, 64-d code space
    k_{h,j} = normalize(code(t_j))             # hash spins s = 2b−1, or param direction
    logits  = tau_h * <q_{h,i}, k_{h,j}>       # + position terms (optional)
    att     = causal softmax(logits)
    v_{h,j} = x_j head slice                   # (+ optional low-rank V adapter)
    out_h   = gate_h * (att_h @ v_h)           # (+ optional low-rank O adapter)

There are **no full W_K / W_V / W_O matrices** (only the shared query encoder
``W_Q``, a per-head temperature ``tau`` and a few small optional modules).
The values are slices of the hidden state; the default value path is an
identity map, so the attention's output magnitude is controlled by ``gate``
or by the optional V/O adapters.

Feature switches (all default to the configuration used in the experiments)
---------------------------------------------------------------------------
keys : {"mix", "hash", "param", "static"}
    Token-code key type.  "mix"/"static": first half of heads use 64-bit hash
    spins, the rest use continuous param directions.  "static" additionally
    removes ``W_Q``: queries are the token's own code direction.
temp : float
    Initial value of the per-head temperature ``native_tau`` (init 8.0).
alibi : {"off", "fixed", "learned"}
    ALiBi-style distance bias ``logits += slope_h * (j − i)``; fixed slopes
    ``m0 * ratio**h`` (0 parameters, non-persistent buffer); learned slopes
    ``softplus(raw_h)`` initialized to the fixed slopes.
gate : float
    If > 0, creates per-head output gates ``cara_gate (H,)`` initialized to
    this value; ``out_h = gate_h * (att_h @ v_h)``.  Default 0.1.  Set 0 to
    disable (no parameter is created).
key_ctx : bool
    Low-rank context-key residual
    ``k ← normalize(k + gamma_h * (x Aᵀ) B_h)`` with ``ctx_A (r, d)``,
    ``ctx_B (H, r, 64)``, ``ctx_gamma (H,)``.  Ignored for ``keys="static"``.
    Default True (rank 8, gamma init 0.05).
relpos : bool
    Learnable relative-position bias table ``cara_relpos (H, rel_max)``:
    ``logits += table[h, clamp(i−j, 0, rel_max−1)]``.  Initialized with the
    ALiBi table when ``relpos_init="alibi"`` (equals ``alibi="fixed"`` at
    initialization) or zeros.  When combined with ``alibi != "off"`` both
    terms are added (specified behaviour).  Default True, max 256, init alibi.
vo_rank : int
    Low-rank V and O adapters: ``v ← v + Bv_h(Av x)`` before attention and
    ``out ← out + Bo(Ao out)`` after the gate.  ``Av/Ao (r, d)`` random init,
    ``Bv (H, D, r)`` / ``Bo (d, r)`` zero init so the initial output equals
    plain CARA exactly.  Default 16.  Set 0 to disable.

Local RNG
---------
Optional parameters (``ctx_*``, ``vo_Av``, ``vo_Ao``) are initialized from
local CPU generators (seed = ``CARA_INIT_SEED + layer_idx*CARA_INIT_STRIDE + kind``).
They never consume the global PyTorch RNG, so switching any option on/off at a
fixed seed leaves every other initial weight identical.

Note on random hash codes
-------------------------
``hash_code`` / ``param_shadow`` are *token identity* codes, not semantic codes
unless a trained code table (e.g. HSH-64) is injected.  Random hash heads
dilute quality; ``keys="param"`` (learned code directions) was the stronger
setting in the experiments.  See ``docs/RESULTS.md``.

Cache
-----
KV cache is not implemented yet: passing ``kv_cache`` raises ``RuntimeError``.
``forward`` returns ``(out, None)`` to remain drop-in compatible with callers
that unpack ``out, new_cache = attn(...)``.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .codes import CODE_DIM, CaraCodeTable, hash_to_spin, param_directions

# Local CPU Generator seeds (kept from the original Cabinet-BNN implementation
# so the standalone module reproduces the published initialisations exactly).
CARA_INIT_SEED = 20261224
CARA_INIT_STRIDE = 1009
_KIND_CTX_A = 1
_KIND_CTX_B = 2
_KIND_VO_AV = 3
_KIND_VO_AO = 4

_KEYS_MODES = ("mix", "hash", "param", "static")
_ALIBI_MODES = ("off", "fixed", "learned")
_RELPOS_INITS = ("alibi", "zero")


def _local_rng(layer_idx: int, kind: int) -> torch.Generator:
    """Deterministic local CPU generator (does not touch the global RNG)."""
    g = torch.Generator(device="cpu")
    g.manual_seed(CARA_INIT_SEED + int(layer_idx) * CARA_INIT_STRIDE + int(kind))
    return g


class CaraAttention(nn.Module):
    """Causal multi-head attention with token-code keys (CARA).

    Args:
        d_model: hidden size (must be divisible by ``n_heads``).
        n_heads: number of attention heads.
        code_table: object with ``hash_code`` (int64 buffer ``(V,)``) and
            ``param_shadow`` (float Parameter ``(V, 64)``).  A
            :class:`CaraCodeTable` can be used standalone; Cabinet-BNN passes
            its shared ``WeightCodeTable``.  The table is referenced, not
            registered as a submodule (so its parameters are not duplicated in
            ``state_dict``); the caller owns and moves it to the device.
        dropout: attention dropout on the softmax weights.
        keys, temp, alibi, alibi_m0, alibi_ratio, gate, key_ctx, key_rank,
        key_gamma, relpos, relpos_max, relpos_init, vo_rank: see module docstring.
        layer_idx: layer index used for local-generator streams (ctx/vo init).
        code_dim: dimensionality of the code/query space (64).

    Shape:
        input ``x``: ``(B, L, d_model)``; ``token_ids``: ``(B, Lk)``.
        output: ``(B, L, d_model)`` and ``None`` (no KV cache).
    """

    def __init__(self, d_model: int, n_heads: int, *,
                 code_table: CaraCodeTable | object | None = None,
                 dropout: float = 0.0,
                 keys: str = "param", temp: float = 8.0,
                 alibi: str = "off", alibi_m0: float = 0.30, alibi_ratio: float = 0.65,
                 gate: float = 0.1,
                 key_ctx: bool = True, key_rank: int = 8, key_gamma: float = 0.05,
                 relpos: bool = True, relpos_max: int = 256, relpos_init: str = "alibi",
                 vo_rank: int = 16,
                 layer_idx: int = 0,
                 code_dim: int = CODE_DIM):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model({d_model}) 必须能被 n_heads({n_heads}) 整除")
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.head_dim = self.d_model // self.n_heads   # value slice dim (D)
        self.code_dim = int(code_dim)                  # query/key space (64)
        if self.code_dim != 64:
            raise ValueError(f"CARA 目前仅支持 64 维码空间（code_dim=64），收到 {self.code_dim}")
        if code_table is None:
            raise ValueError("CaraAttention 需要 code_table（带 hash_code 与 param_shadow 的码表对象）")
        self.dropout = nn.Dropout(float(dropout))
        self.layer_idx = int(layer_idx)

        # Same non-registering reference trick as Cabinet-BNN: the code table
        # belongs to the surrounding model, not to each layer.
        object.__setattr__(self, "_code_table_ref", code_table)

        # ---- parameters (creation order preserved from Cabinet-BNN) ----
        self.native_tau = nn.Parameter(torch.full((n_heads,), float(temp)))
        if keys not in _KEYS_MODES:
            raise ValueError(f"未知 ATTN_CARA_KEYS: {keys}")
        self.keys = keys
        _vo_rank = int(vo_rank)
        if _vo_rank < 0:
            raise ValueError(f"ATTN_CARA_VO_RANK 必须 >= 0，收到 {_vo_rank}")
        self.vo_rank = _vo_rank
        if keys != "static":
            # Query encoder only: d_model -> n_heads * 64 (code space).
            self.wq = nn.Linear(self.d_model, self.n_heads * self.code_dim, bias=False)

        if alibi not in _ALIBI_MODES:
            raise ValueError(f"未知 ATTN_CARA_ALIBI: {alibi}")
        self.alibi = alibi
        if alibi != "off":
            m_init = float(alibi_m0) * (float(alibi_ratio) ** torch.arange(n_heads, dtype=torch.float64))
            if alibi == "fixed":
                # Non-persistent buffer: not in state_dict, moves with .to(device).
                self.register_buffer("cara_alibi_slopes", m_init.to(torch.float32), persistent=False)
            else:
                # raw_h = log(expm1(m_h)) => softplus(raw_h) == m_h.
                # m0 <= 0 would make expm1(0)=0 -> log(0); clamp to a tiny positive slope.
                m_pos = m_init.clamp_min(1e-8)
                raw = torch.log(torch.expm1(m_pos)).to(torch.float32)
                self.cara_alibi_raw = nn.Parameter(raw)

        if float(gate) > 0:
            self.cara_gate = nn.Parameter(torch.full((n_heads,), float(gate)))

        if key_ctx and keys != "static":
            rank = int(key_rank)
            if rank < 1:
                raise ValueError(f"ATTN_CARA_KEY_RANK 必须 >= 1，收到 {rank}")
            g_a = _local_rng(layer_idx, _KIND_CTX_A)
            g_b = _local_rng(layer_idx, _KIND_CTX_B)
            self.ctx_A = nn.Parameter(
                torch.randn(rank, self.d_model, generator=g_a, device="cpu") / math.sqrt(self.d_model))
            self.ctx_B = nn.Parameter(
                torch.randn(n_heads, rank, self.code_dim, generator=g_b, device="cpu") / math.sqrt(rank))
            self.ctx_gamma = nn.Parameter(torch.full((n_heads,), float(key_gamma)))

        if relpos:
            if relpos_init not in _RELPOS_INITS:
                raise ValueError(f"未知 ATTN_CARA_RELPOS_INIT: {relpos_init}")
            rel_max = int(relpos_max)
            if rel_max < 1:
                raise ValueError(f"ATTN_CARA_RELPOS_MAX 必须 >= 1，收到 {rel_max}")
            if relpos_init == "alibi":
                slopes = float(alibi_m0) * (float(alibi_ratio) ** torch.arange(n_heads, dtype=torch.float64))
                dists = torch.arange(rel_max, dtype=torch.float64)
                table = -(slopes[:, None] * dists[None, :])
                self.cara_relpos = nn.Parameter(table.to(torch.float32))
            else:
                self.cara_relpos = nn.Parameter(torch.zeros(n_heads, rel_max))

        if _vo_rank > 0:
            g_av = _local_rng(layer_idx, _KIND_VO_AV)
            g_ao = _local_rng(layer_idx, _KIND_VO_AO)
            self.vo_Av = nn.Parameter(
                torch.randn(_vo_rank, self.d_model, generator=g_av, device="cpu") / math.sqrt(self.d_model))
            self.vo_Bv = nn.Parameter(torch.zeros(n_heads, self.head_dim, _vo_rank))
            self.vo_Ao = nn.Parameter(
                torch.randn(_vo_rank, self.d_model, generator=g_ao, device="cpu") / math.sqrt(self.d_model))
            self.vo_Bo = nn.Parameter(torch.zeros(self.d_model, _vo_rank))

    # ------------------------------------------------------------------ codes
    def _cara_codes(self, ids: torch.Tensor):
        """Return ``(hb, pfu)`` with shape ``ids.shape + (64,)``.

        hb  : low-64-bit hash code as ±1 spins (s = 2b − 1), indexed by ``ids``.
        pfu : L2-normalized ``param_shadow`` directions, indexed by ``ids``.
        """
        tab = self._code_table_ref
        hc = tab.hash_code.to(ids.device)
        hb = hash_to_spin(hc, self.code_dim)[ids]
        pfu = param_directions(tab.param_shadow.to(ids.device))[ids]
        return hb, pfu

    # ---------------------------------------------------------------- forward
    def _cara_forward(self, x: torch.Tensor, token_ids: torch.Tensor | None,
                      kv_cache: dict | None):
        """CARA forward: unit-direction queries/keys, cos = ⟨q, k⟩, logits = τ_h·cos."""
        if kv_cache is not None:
            raise RuntimeError("ATTN_NATIVE(CARA) 暂不支持 KV cache")
        assert token_ids is not None, "ATTN_NATIVE(CARA) 需要 token_ids"
        B, L, d = x.shape
        H = self.n_heads
        D = self.head_dim
        if self._code_table_ref.param_shadow.shape[-1] != self.code_dim:
            raise ValueError(
                f"CARA param 码方向必须为 {self.code_dim} 维（param_shadow 列数），"
                f"收到 {self._code_table_ref.param_shadow.shape[-1]}")
        # key_ctx requires token_ids to be aligned with query positions; without
        # key_ctx keep the legacy behaviour (longer ids are truncated to the last L).
        if getattr(self, "ctx_A", None) is not None and token_ids.shape[1] != L:
            raise ValueError(
                f"CARA key_ctx 要求 token_ids 长度 == 查询位置数 L，"
                f"收到 token_ids 长度 {token_ids.shape[1]} 与 L {L}")
        ids = token_ids[:, -L:] if token_ids.shape[1] != L else token_ids
        Lk = ids.shape[1]
        mode = self.keys
        if mode == "hash":
            head_is_hash = torch.ones(H, dtype=torch.bool, device=x.device)
        elif mode == "param":
            head_is_hash = torch.zeros(H, dtype=torch.bool, device=x.device)
        else:                                                 # "mix" / "static"
            hs = H // 2
            head_is_hash = torch.arange(H, device=x.device) < hs

        hb, pfu = self._cara_codes(ids)                       # (B,Lk,64)
        hb = hb.to(x.dtype)
        pfu = pfu.to(x.dtype)
        k_hash = F.normalize(hb, dim=-1, eps=1e-8)            # ±1 vector / 8
        k_param = pfu                                         # unit direction
        sel = head_is_hash.view(1, H, 1, 1)
        k = torch.where(sel, k_hash.unsqueeze(1), k_param.unsqueeze(1))   # (B,H,Lk,64)

        # ---- optional low-rank context-key residual ----
        if getattr(self, "ctx_A", None) is not None:
            rank = self.ctx_A.shape[0]
            z = torch.matmul(x.reshape(-1, d), self.ctx_A.t()).view(B, L, rank)
            ctx = torch.matmul(z.unsqueeze(1), self.ctx_B)     # (B,H,L,64)
            ctx = ctx.to(k.dtype) * self.ctx_gamma.view(1, H, 1, 1).to(k.dtype)
            k = F.normalize(k + ctx, dim=-1, eps=1e-8)

        if mode == "static":
            # Zero query parameters: hash heads query with their own hash
            # direction, param heads with their own param direction.
            q = torch.where(sel, k_hash.unsqueeze(1), k_param.unsqueeze(1))
        else:
            q = self.wq(x).view(B, L, H, self.code_dim).transpose(1, 2)  # (B,H,L,64)
            q = F.normalize(q, dim=-1, eps=1e-8)

        cos = torch.matmul(q, k.transpose(-2, -1))            # (B,H,L,Lk)
        logits = cos * self.native_tau.view(1, H, 1, 1)
        qi = torch.arange(L, device=x.device).unsqueeze(1)
        ki = torch.arange(Lk, device=x.device).unsqueeze(0)

        # ---- ALiBi-style distance bias (before the causal mask; j−i ≤ 0 for j≤i) ----
        alibi_raw = getattr(self, "cara_alibi_raw", None)
        if alibi_raw is not None:
            slopes = F.softplus(alibi_raw).to(logits.dtype)
        else:
            slopes = getattr(self, "cara_alibi_slopes", None)
            if slopes is not None:
                slopes = slopes.to(logits.dtype)
        if slopes is not None:
            logits = logits + slopes.view(1, H, 1, 1) * (ki - qi).to(logits.dtype)

        # ---- learnable relative-position bias: table[h, clamp(i−j, 0, rel_max−1)] ----
        relpos = getattr(self, "cara_relpos", None)
        if relpos is not None:
            max_d = relpos.shape[1] - 1
            dist_rel = (qi - ki).clamp(min=0, max=max_d)
            logits = logits + relpos[:, dist_rel].unsqueeze(0).to(logits.dtype)

        future = ki > qi                                      # True = masked
        logits = logits.masked_fill(future.unsqueeze(0).unsqueeze(0), float("-inf"))
        att = F.softmax(logits, dim=-1)
        att = torch.nan_to_num(att, nan=0.0)
        att = self.dropout(att)

        v = x.view(B, L, H, D).transpose(1, 2)                # (B,H,L,D)
        # ---- optional low-rank V adapter (Bv zero-init -> initial Δ = 0) ----
        vo_av = getattr(self, "vo_Av", None)
        if vo_av is not None:
            r_vo = vo_av.shape[0]
            z_v = torch.matmul(x.reshape(-1, d), vo_av.t()).view(B, L, r_vo)
            dv = torch.einsum("blr,hdr->bhld", z_v.to(self.vo_Bv.dtype), self.vo_Bv)
            v = v + dv.to(v.dtype)

        out = att @ v                                         # (B,H,L,D)
        # ---- per-head output gate ----
        cara_gate = getattr(self, "cara_gate", None)
        if cara_gate is not None:
            out = out * cara_gate.view(1, H, 1, 1).to(out.dtype)

        out = out.transpose(1, 2).reshape(B, L, d)
        # ---- optional low-rank O adapter (Bo zero-init -> initial Δ = 0) ----
        vo_ao = getattr(self, "vo_Ao", None)
        if vo_ao is not None:
            u_o = torch.matmul(out, vo_ao.t())                 # (B,L,r)
            d_o = torch.matmul(u_o.to(self.vo_Bo.dtype), self.vo_Bo.t())
            out = out + d_o.to(out.dtype)
        return out, None

    def forward(self, x: torch.Tensor, kv_cache: dict | None = None,
                return_cache: bool = False, token_ids: torch.Tensor | None = None):
        """Causal CARA forward.

        Args:
            x: hidden states ``(B, L, d_model)``.
            token_ids: token indices ``(B, L)`` used to look up codes.
            kv_cache: must be ``None`` (KV cache is not supported yet).
            return_cache: ignored; always returns ``None`` as the second item.

        Returns:
            ``(out, None)`` where ``out`` has shape ``(B, L, d_model)``.
        """
        return self._cara_forward(x, token_ids, kv_cache)

    def extra_repr(self) -> str:
        bits = [f"d_model={self.d_model}", f"n_heads={self.n_heads}", f"keys={self.keys}"]
        if hasattr(self, "cara_gate"):
            bits.append("gate=on")
        if getattr(self, "cara_relpos", None) is not None:
            bits.append(f"relpos={tuple(self.cara_relpos.shape)}")
        if getattr(self, "ctx_A", None) is not None:
            bits.append(f"key_ctx_r={self.ctx_A.shape[0]}")
        if getattr(self, "vo_Av", None) is not None:
            bits.append(f"vo_rank={self.vo_Av.shape[0]}")
        return ", ".join(bits)

# -*- coding: utf-8 -*-
"""End-to-end check: a tiny CARA language model can memorise a fixed batch (CPU, seconds)."""
from __future__ import annotations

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

from cara_attention import CaraAttention, CaraCodeTable, CaraConfig  # noqa: E402


class TinyCaraBlock(nn.Module):
    def __init__(self, d: int, n_heads: int, table: CaraCodeTable, layer_idx: int, legacy: bool = False):
        super().__init__()
        self.norm1 = nn.LayerNorm(d)
        if legacy:
            self.attn = CaraAttention(d, n_heads, code_table=table, layer_idx=layer_idx,
                                      **CaraConfig.legacy().to_kwargs())
        else:
            self.attn = CaraAttention(d, n_heads, code_table=table, layer_idx=layer_idx,
                                      keys="param", temp=8.0, gate=0.1, key_ctx=True, key_rank=4,
                                      key_gamma=0.05, relpos=True, relpos_max=16, relpos_init="alibi",
                                      vo_rank=4)
        self.norm2 = nn.LayerNorm(d)
        self.fc1 = nn.Linear(d, 2 * d)
        self.fc2 = nn.Linear(2 * d, d)

    def forward(self, h: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
        h = h + self.attn(self.norm1(h), token_ids=ids)[0]
        h = h + self.fc2(F.silu(self.fc1(self.norm2(h))))
        return h


class TinyCaraLM(nn.Module):
    def __init__(self, vocab: int = 32, d: int = 32, n_heads: int = 2, n_layers: int = 2, legacy: bool = False):
        super().__init__()
        self.table = CaraCodeTable(vocab, seed=1)
        self.embed = nn.Embedding(vocab, d)
        nn.init.normal_(self.embed.weight, std=0.02)
        self.blocks = nn.ModuleList([TinyCaraBlock(d, n_heads, self.table, i, legacy=legacy)
                                     for i in range(n_layers)])
        self.norm_f = nn.LayerNorm(d)
        self.lm_head = nn.Linear(d, vocab, bias=False)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        h = self.embed(ids)
        for blk in self.blocks:
            h = blk(h, ids)
        return self.lm_head(self.norm_f(h))


def test_tiny_cara_lm_overfits_fixed_batch():
    torch.manual_seed(0)
    V, Bn, Ln = 32, 4, 16
    model = TinyCaraLM(vocab=V, d=32, n_heads=2, n_layers=2)
    g = torch.Generator().manual_seed(123)
    ids = torch.randint(0, V, (Bn, Ln), generator=g)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.0, betas=(0.9, 0.99))

    def loss_fn() -> torch.Tensor:
        logits = model(ids)
        return F.cross_entropy(logits[:, :-1].reshape(-1, V), ids[:, 1:].reshape(-1))

    model.train()
    first = None
    grad_flags = None
    for step in range(150):
        opt.zero_grad(set_to_none=True)
        loss = loss_fn()
        if first is None:
            first = float(loss.detach())
        loss.backward()
        if step == 0:
            params = dict(model.named_parameters())
            grad_flags = {
                "attn.wq": params["blocks.0.attn.wq.weight"].grad is not None and float(params["blocks.0.attn.wq.weight"].grad.abs().sum()) > 0,
                "attn.tau": params["blocks.0.attn.native_tau"].grad is not None and float(params["blocks.0.attn.native_tau"].grad.abs().sum()) > 0,
                "code_table": params["table.param_shadow"].grad is not None and float(params["table.param_shadow"].grad.abs().sum()) > 0,
                "embed": params["embed.weight"].grad is not None and float(params["embed.weight"].grad.abs().sum()) > 0,
            }
        opt.step()
    final = float(loss_fn().detach())
    assert grad_flags is not None and all(grad_flags.values()), grad_flags
    assert final == final and abs(final) < 1e3, f"non-finite loss: {final}"
    assert first is not None and first > 2.5
    assert final < 0.5 * first, f"expected substantial overfit: {first:.4f} -> {final:.4f}"
    assert final < 1.0, f"expected near-zero training loss after memorising 4x16 tokens, got {final:.4f}"


def test_legacy_cara_module_runs_in_same_lm():
    torch.manual_seed(0)
    model = TinyCaraLM(vocab=24, d=32, n_heads=2, n_layers=1, legacy=True)
    assert set(model.blocks[0].attn.state_dict().keys()) == {"wq.weight", "native_tau"}
    ids = torch.randint(0, 24, (2, 8))
    logits = model(ids)
    assert tuple(logits.shape) == (2, 8, 24) and bool(torch.isfinite(logits).all())
    loss = F.cross_entropy(logits[:, :-1].reshape(-1, 24), ids[:, 1:].reshape(-1))
    loss.backward()
    assert model.blocks[0].attn.wq.weight.grad is not None
    assert model.blocks[0].attn.native_tau.grad is not None
    assert float(model.blocks[0].attn.wq.weight.grad.abs().sum()) > 0
    assert model.table.param_shadow.grad is not None and float(model.table.param_shadow.grad.abs().sum()) > 0

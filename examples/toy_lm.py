# -*- coding: utf-8 -*-
"""Toy CARA language model — a self-contained CPU demo.

Task: sequences are generated from one of several hidden 4-token cycles
(e.g. ``…a b c d a b c d…``).  The model sees a prefix and must predict the
next token; with causal attention it learns to identify the cycle and its
phase from the recent tokens and then predicts with near-zero loss.

The small decoder-only LM uses full-stack :class:`cara_attention.CaraAttention`
layers (no standard attention).  Everything runs on CPU in a few seconds.

Usage::

    python examples/toy_lm.py                 # train 400 steps + save loss curve
    python examples/toy_lm.py --steps 200 --no-plot
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cara_attention import CaraAttention, CaraCodeTable  # noqa: E402

VOCAB = 32            # N_MOTIFS(8) × MOTIF_LEN(4) disjoint tokens
N_MOTIFS = 8
MOTIF_LEN = 4
SEQ_LEN = 24
D_MODEL = 64
N_HEADS = 2
N_LAYERS = 2


class ToyBlock(nn.Module):
    def __init__(self, d: int, n_heads: int, table: CaraCodeTable, layer_idx: int, max_len: int):
        super().__init__()
        self.norm1 = nn.RMSNorm(d)
        # Full-stack CARA: param keys, output gate, context keys, relative-position
        # table, low-rank V/O adapters.  All switches are explicit for clarity.
        self.attn = CaraAttention(
            d, n_heads, code_table=table, layer_idx=layer_idx,
            keys="param", temp=8.0, gate=0.1,
            key_ctx=True, key_rank=4, key_gamma=0.05,
            relpos=True, relpos_max=max_len, relpos_init="alibi",
            vo_rank=4, alibi="off",
        )
        self.norm2 = nn.RMSNorm(d)
        self.fc1 = nn.Linear(d, 2 * d)
        self.fc2 = nn.Linear(2 * d, d)

    def forward(self, h: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
        h = h + self.attn(self.norm1(h), token_ids=ids)[0]
        h = h + self.fc2(F.silu(self.fc1(self.norm2(h))))
        return h


class ToyCaraLM(nn.Module):
    def __init__(self, vocab: int = VOCAB, d: int = D_MODEL, n_heads: int = N_HEADS,
                 n_layers: int = N_LAYERS, max_len: int = SEQ_LEN):
        super().__init__()
        self.code_table = CaraCodeTable(vocab, seed=1)
        self.embed = nn.Embedding(vocab, d)
        nn.init.normal_(self.embed.weight, std=0.02)
        self.blocks = nn.ModuleList(
            [ToyBlock(d, n_heads, self.code_table, i, max_len) for i in range(n_layers)])
        self.norm_f = nn.RMSNorm(d)
        self.lm_head = nn.Linear(d, vocab, bias=False)
        nn.init.normal_(self.lm_head.weight, std=0.02)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        h = self.embed(ids)
        for blk in self.blocks:
            h = blk(h, ids)
        return self.lm_head(self.norm_f(h))


def build_motifs(vocab: int = VOCAB, n_motifs: int = N_MOTIFS, motif_len: int = MOTIF_LEN) -> torch.Tensor:
    """Hidden cycles: disjoint groups of 4 tokens with random order inside each group."""
    g = torch.Generator().manual_seed(20261225)
    rows = []
    for m in range(n_motifs):
        base = torch.arange(m * motif_len, (m + 1) * motif_len)
        rows.append(base[torch.randperm(motif_len, generator=g)])
    return torch.stack(rows)          # (n_motifs, motif_len)


def make_batch(motifs: torch.Tensor, batch: int, length: int, generator: torch.Generator) -> torch.Tensor:
    """Sample sequences from a random motif and a random phase."""
    n_motifs, motif_len = motifs.shape
    m = torch.randint(0, n_motifs, (batch,), generator=generator)
    phase = torch.randint(0, motif_len, (batch,), generator=generator)
    t = torch.arange(length).unsqueeze(0)
    tok = motifs[m.unsqueeze(1), (phase.unsqueeze(1) + t) % motif_len]
    return tok.long()


@torch.no_grad()
def evaluate(model: nn.Module, ids: torch.Tensor) -> float:
    model.eval()
    logits = model(ids)
    loss = F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]), ids[:, 1:].reshape(-1))
    model.train()
    return float(loss)


def main() -> int:
    ap = argparse.ArgumentParser(description="Toy CARA language model (CPU demo)")
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-plot", action="store_true")
    ap.add_argument("--out", type=str, default=str(Path(__file__).resolve().parent / "cara_toy_loss.png"))
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    motifs = build_motifs()
    model = ToyCaraLM()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"ToyCaraLM: params={n_params:,}  d={D_MODEL} heads={N_HEADS} layers={N_LAYERS} "
          f"vocab={VOCAB} seq_len={SEQ_LEN}  task={N_MOTIFS} hidden 4-cycles")
    print(f"training on CPU: steps={args.steps} batch={args.batch} lr={args.lr} seed={args.seed}")

    train_gen = torch.Generator().manual_seed(1000 + args.seed)
    eval_gen = torch.Generator().manual_seed(777)
    eval_ids = make_batch(motifs, 128, SEQ_LEN, eval_gen)       # fixed held-out sequences
    probe_ids = make_batch(motifs, 128, SEQ_LEN, torch.Generator().manual_seed(555))  # fixed training-distribution probe

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01, betas=(0.9, 0.99))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=args.lr * 0.1)

    step_train: list[float] = []
    val_points: list[tuple[int, float]] = []
    probe_points: list[tuple[int, float]] = [(0, evaluate(model, probe_ids))]
    val_points.append((0, evaluate(model, eval_ids)))
    print(f"step    0 | train_loss {step_train and '' or '   -   '} | probe_loss {probe_points[0][1]:.4f} | val_loss {val_points[0][1]:.4f}")
    t0 = time.time()
    model.train()
    for step in range(1, args.steps + 1):
        ids = make_batch(motifs, args.batch, SEQ_LEN, train_gen)
        logits = model(ids)
        loss = F.cross_entropy(logits[:, :-1].reshape(-1, VOCAB), ids[:, 1:].reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        step_train.append(float(loss.detach()))
        if step % 20 == 0 or step == args.steps:
            p = evaluate(model, probe_ids)
            v = evaluate(model, eval_ids)
            probe_points.append((step, p))
            val_points.append((step, v))
            if step % 100 == 0 or step == args.steps or step == 20:
                print(f"step {step:4d} | train_loss {step_train[-1]:.4f} | probe_loss {p:.4f} | val_loss {v:.4f} | "
                      f"lr {opt.param_groups[0]['lr']:.2e} | {time.time() - t0:.1f}s")

    print(f"\nvalidation loss: {val_points[0][1]:.4f} -> {val_points[-1][1]:.4f} "
          f"(random baseline ln({VOCAB}) = {torch.log(torch.tensor(float(VOCAB))).item():.4f})")

    if not args.no_plot:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except Exception as exc:  # pragma: no cover - optional dependency
            print(f"[plot] matplotlib not available ({exc}); skipping plot (pip install 'cara-attention[viz]')")
            return 0
        steps = list(range(1, len(step_train) + 1))
        # moving average of the noisy per-batch training loss
        w = 20
        smooth = [sum(step_train[max(0, i - w + 1):i + 1]) / len(step_train[max(0, i - w + 1):i + 1]) for i in range(len(step_train))]
        fig, ax = plt.subplots(figsize=(8.6, 4.8), dpi=140)
        ax.plot(steps, step_train, color="#8ecae6", lw=0.9, alpha=0.55, label="train loss (per batch)")
        ax.plot(steps, smooth, color="#023047", lw=2.0, label=f"train loss (moving avg, window {w})")
        xs = [p[0] for p in val_points]
        ax.plot(xs, [p[1] for p in val_points], color="#d62828", lw=2.4, marker="o", ms=3.5,
                label="validation loss (held-out)")
        ax.axhline(float(torch.log(torch.tensor(float(VOCAB)))), color="gray", ls=":", lw=1.2, label=f"uniform baseline ln({VOCAB})")
        ax.set_xlabel("optimizer step")
        ax.set_ylabel("cross-entropy loss (nats / token)")
        ax.set_title("Toy CARA language model — learning to predict hidden 4-cycles")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8.5, loc="upper right")
        fig.tight_layout()
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out)
        print(f"[plot] saved {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

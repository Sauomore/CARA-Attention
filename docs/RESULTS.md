# CARA-Attention — experimental results

This document collects the Cabinet_BNN experiments that motivate and validate this package.
All numbers are **validation cross-entropy in nats per token** (lower is better). The
implementation used to produce them is numerically identical (bit-for-bit on the parity suite)
to the standalone `cara_attention` package in this repository.

> **Scope and honesty.** These are small-scale research results: one base-size model
> (`d_model=512`, 8 layers, 8 heads, 34–40M parameters), a small mixed corpus, 5000 optimizer
> steps per run, a single RTX 4060 Laptop 8 GB GPU (~17–24 min per arm). Most ablation arms
> are single-seed; differences of ~0.01 nats or less are seed-noise scale (the identity full
> stack has seed sd = 0.0148). Treat the findings as reproducible mechanism evidence on a
> small model, not as large-LLM benchmark claims.

## Protocol

| Item | Value |
|---|---|
| Model preset | `base`: `d_model=512`, `n_heads=8`, `n_layers=8`, `d_ff=2048`, `ctx=256` |
| Per-token weight code | `k_basis=8`, `rank=32`, `param_bits=64` |
| FFN | `ffn_mode="code"` |
| Batch | 8 sequences × 1 accumulation step |
| Steps / schedule | 5000, warmup 100, cosine `lr=3e-4` → `3e-5` |
| Optimizer | AdamW, `wd=0.1`, gradient clipping 1.0 |
| Precision | fp16 AMP |
| Data | `data/corpus_mixed` |
| Default seed | 2024 |
| CARA task config (final) | `keys="param"`, `temp=8.0`, `gate=0.1`, `key_ctx=True(rank 8, γ=0.05)`, `relpos=True(max 256, init alibi)`, `vo_rank=16`, `alibi="off"` |

`ACT=identity, CODE=identity` = soft regime: continuous activations and continuous code bits.
`ACT=sign` / `CODE=sign` use straight-through binary signs (hard binary codes when both are `sign`).

Training/eval code: [Cabinet_BNN](https://github.com/Sauomore/Cabinet_BNN). The CARA attention
layer inside it is this package; see the main README for the CLI/global-switch mapping.

## 1. Training from scratch with soft codes (`identity/identity`)

All arms below use `seed=2024`; MHA = 6.8960 with 40,477,184 parameters.

| Arm | Switch(es) added | Trainable params | Val loss | Δ vs MHA |
|---|---|---:|---:|---:|
| Standard MHA | — | 40,477,184 | 6.8960 | 0 |
| CARA v1 `static` | `keys="static"` (no `W_Q`) | 32,088,640 | 7.4339 | +0.5379 |
| CARA v1 `hash` | `keys="hash"` | 34,185,792 | 7.3843 | +0.4883 |
| CARA v1 `mix` | `keys="mix"` | 34,185,792 | 7.3202 | +0.4242 |
| CARA v1 `param` | `keys="param"` | 34,185,792 | 7.3124 | +0.4164 |
| v2 alibi | `alibi="fixed"` | 34,185,792 | 6.9196 | +0.0236 |
| v2 gate | `gate=0.1` | 34,185,856 | 7.0842 | +0.1882 |
| v2 key context | `key_ctx=True(rank 8, γ=0.05)` | 34,251,392 | 7.1481 | +0.2521 |
| v3 V/O adapters | `vo_rank=16` | 34,447,936 | 7.2438 | +0.3478 |
| v3 relpos | `relpos=True(max 256, init alibi)` | 34,202,176 | 6.8877 | −0.0083 |
| v3 relpos + gate | `relpos=True, gate=0.1` | 34,202,240 | 6.7748 | −0.1212 |
| **v3 full stack** | `relpos, gate=0.1, key_ctx(rank 8), vo_rank=16` | 34,529,984 | **6.6362** | **−0.2598** |

Parameter deltas over CARA v1 `param` (34,185,792), total across 8 layers:

- gate: +64 (8 heads × 8 layers)
- key context: +65,600 (rank 8: `ctx_A` 8×512=4096, `ctx_B` 8×8×64=4096, `ctx_gamma` 8 → 8200/layer)
- V/O adapters: +262,144 (rank 16: `vo_Av` 16×512, `vo_Bv` 8×64×16, `vo_Ao` 16×512, `vo_Bo` 512×16 → 32,768/layer)
- relpos: +16,384 (8 heads × 256 entries × 8 layers)
- full stack: +344,192 → 34,529,984 = **5,947,200 fewer parameters than MHA (−14.7%)**

**Observations**

- Raw v1 CARA is far behind MHA (+0.42 nats). Trainable `param` keys beat `mix`, random `hash` and
  `static`; dynamic queries from `W_Q` help (`static` 7.4339 → `param` 7.3124, −0.1215).
- **Position priors are the single largest effect**: fixed zero-parameter ALiBi slopes improve CARA
  `param` by −0.3928 to 6.9196, already close to MHA (+0.0236). A learnable per-head relpos table
  initialized to the ALiBi table improves further to 6.8877 (−0.4247 vs `param`, −0.0319 vs fixed ALiBi,
  −0.0083 vs MHA): this is the first CARA arm at/below MHA parity. The learned table keeps a decay
  pattern close to ALiBi at long distances.
- Stacking relpos + gate (6.7748), then adding context keys and V/O adapters (6.6362) gives the best
  CARA. The gate stays positive after training in the full-stack runs.
- `relpos_max=256` = training context length; distances beyond the table are clamped.

## 2. Seed replication (soft codes, full stack)

| Seed | CARA full stack | MHA identity | Δ (CARA − MHA) |
|---:|---:|---:|---:|
| 2024 | 6.6362 | 6.8960 | −0.2598 |
| 2025 | 6.6521 | 6.9004 | −0.2483 |
| 2026 | 6.6225 | not run | — |
| **Mean ± sd (CARA)** | **6.6369 ± 0.0148** | — | — |

All three CARA seed runs land at or below the MHA control value; on the two seeds with matched MHA
controls the advantage is −0.248 to −0.260 nats, larger than the seed-to-seed spread (sd 0.0148).
MHA controls were run under the same protocol.
Absolute values shifted slightly between the seed-2024 baseline and later runs; all comparisons
above are within matched runs/protocol.

## 3. Hard binary codes (`sign`) trained from scratch — negative result

| Mode | MHA | CARA full stack | CARA − MHA |
|---|---:|---:|---:|
| `ACT=identity, CODE=identity` | 6.8960 | 6.6362 | **−0.2598** |
| `ACT=identity, CODE=sign` | 6.8975 | 6.8648 | −0.0327 |
| `ACT=sign, CODE=identity` | ~7.176 (older baseline) | 7.2422 | +0.0661 |
| `ACT=sign, CODE=sign` | **7.2864** | 7.3546 | **+0.0682** |

- Turning only the code bits into signs (`CODE=sign`, continuous activations) costs CARA little on
  top of MHA's change: CARA stays 0.033 nats better than MHA in that regime (single seed, within a
  few seed-noise steps).
- Turning the activations binary (`ACT=sign`) is the dominant cost for CARA: it loses its relative
  advantage; with both factors hard, training from scratch is **+0.0682 nats worse** than MHA.
- Under hard codes gate values grow (to ~0.2–0.26) and V/O norms grow; the network tries to compensate.

## 4. Soft→hard warm start

Method: start from a trained `identity/identity` checkpoint and continue for another 5000 steps at
the target mode with a fresh optimizer and LR schedule (`--init-from`, optimizer/step reset).
Checkpoint loading was verified in every run: `[初始化] 从 final.pt 加载模型权重`, missing 0,
unexpected 0, original checkpoint step 5000 and the recorded start val loss. All warm-start runs
completed rc=0 without NaN/divergence/OOM.

Start checkpoints:

| Start | Path (Cabinet_BNN machine) | Step / val |
|---|---|---:|
| CARA full stack, seed 2024 | `E:\Cabinet-BNN-runs\attn_cara_v2\v3_relpos_gate_keyctx_vo\final.pt` | 5000 / 6.6362 |
| CARA full stack, seed 2025 | `E:\Cabinet-BNN-runs\attn_cara_v2\v3_relpos_gate_keyctx_vo_s2025\final.pt` | 5000 / 6.6521 |
| MHA, seed 2024 | `results\code_parity\attribution\code_identity_lr3e-4\final.pt` | 5000 / 6.8960 |
| MHA, seed 2025 | `results\code_parity\seed_variance\code_identity_seed2025\final.pt` | 5000 / 6.9004 |

### 4.1 Results

| Seed | Start → target | Arm | Params | Minutes | Final val | Δ vs start | Same-wave CARA − MHA |
|---:|---|---|---:|---:|---:|---:|---:|
| 2024 | identity → ACT=sign only | `mha_warm_actsign` | 40,477,184 | 17.0 | 6.6246 | −0.2714 | — |
| 2024 | identity → ACT=sign only | `v3_full_warm_actsign` | 34,529,984 | 20.8 | 6.6336 | −0.0026 | **+0.0090** |
| 2024 | identity → ACT=sign, CODE=sign | `mha_warm_signsign` | 40,477,184 | 18.6 | 6.6569 | −0.2391 | — |
| 2024 | identity → ACT=sign, CODE=sign | `v3_full_warm_signsign` | 34,529,984 | 22.8 | **6.6544** | +0.0182 | **−0.0026** |
| 2025 | identity → ACT=sign, CODE=sign | `mha_warm_signsign_s2025` | 40,477,184 | 19.2 | **6.6636** | −0.2368 | — |
| 2025 | identity → ACT=sign, CODE=sign | `v3_full_warm_signsign_s2025` | 34,529,984 | 23.0 | 6.6774 | +0.0253 | **+0.0138** |

Reference from-scratch hard-code numbers (seed 2024): MHA 7.2864, CARA full stack 7.3546.
Warm start gains vs from-scratch hard codes: CARA seed 2024 −0.7002; MHA seed 2024 −0.6295.
(The seed-2025 from-scratch baseline was not separately run; the same seed-2024 hard-code reference
is listed for scale only.)

### 4.2 Validation curves (eval every 500 steps)

| Arm | 500 | 1000 | 1500 | 2000 | 2500 | 3000 | 3500 | 4000 | 4500 | 5000 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `mha_warm_actsign` | 7.0639 | 6.9512 | 6.8938 | 6.8531 | 6.7807 | 6.7282 | 6.6910 | 6.6630 | 6.6335 | 6.6246 |
| `v3_full_warm_actsign` | 7.3081 | 7.1184 | 6.9967 | 6.9266 | 6.8302 | 6.7499 | 6.7115 | 6.6736 | 6.6485 | 6.6336 |
| `mha_warm_signsign` | 7.1901 | 7.0241 | 6.9537 | 6.8975 | 6.8177 | 6.7673 | 6.7314 | 6.6889 | 6.6651 | 6.6569 |
| `v3_full_warm_signsign` | 7.2271 | 7.0292 | 6.9409 | 6.8702 | 6.8011 | 6.7449 | 6.7133 | 6.6893 | 6.6629 | 6.6544 |
| `mha_warm_signsign_s2025` | 7.1679 | 7.0322 | 6.9501 | 6.9063 | 6.8275 | 6.7811 | 6.7341 | 6.6958 | 6.6694 | 6.6636 |
| `v3_full_warm_signsign_s2025` | 7.2226 | 7.0436 | 6.9547 | 6.8966 | 6.8200 | 6.7705 | 6.7363 | 6.7031 | 6.6811 | 6.6774 |

Same-step difference CARA − MHA:

- **ACT=sign only, seed 2024:** +0.2442, +0.1672, +0.1029, +0.0735, +0.0495, +0.0217, +0.0205,
  +0.0106, +0.0150, +0.0090. CARA starts further behind after the switch, closes the gap steadily,
  ends slightly behind (+0.009; essentially tied).
- **sign/sign, seed 2024:** +0.0370, +0.0051, −0.0128, −0.0273, −0.0166, −0.0224, −0.0181, +0.0004,
  −0.0022, −0.0026. MHA leads early, CARA leads mid-training by ~0.02, final is a tie (−0.0026).
- **sign/sign, seed 2025:** +0.0547, +0.0114, +0.0046, −0.0097, −0.0075, −0.0106, +0.0022, +0.0073,
  +0.0117, +0.0138. Mixed early; MHA leads at the end by +0.0138.

**Two-seed summary (fully hard, warm start):** CARA mean (6.6544 + 6.6774)/2 = **6.6659**; MHA mean
(6.6569 + 6.6636)/2 = **6.6603**; CARA − MHA = **+0.0056 nats** on average (MHA marginally lower;
practically tied). The sign of the difference flips between seeds, so single-seed "CARA wins by
0.0026" should not be over-interpreted. CARA keeps **5.95M fewer parameters (−14.7%)**.

One pattern is consistent across both seeds: warm-started CARA ends slightly **above** its own
identity starting point (+0.0182 seed 2024, +0.0253 seed 2025), whereas warm-started MHA improves a
lot over its identity start (−0.2391 / −0.2368). Before hard codes, CARA was 0.26 nats better than
MHA; after warm-started hard codes, both are at ~6.65–6.68.

### 4.3 Post-warm-start weight probes

| Probe | CARA warm ACT=sign only (s2024) | CARA warm sign/sign (s2024) | CARA warm sign/sign (s2025) |
|---|---|---|---|
| `native_tau` mean (min–max) | 8.295 (7.932–8.855) | 8.269 (7.568–8.902) | 8.243 (7.566–8.879) |
| `cara_gate` mean (min–max) | 0.4322 (0.1250–0.7689) | 0.3297 (0.1049–0.7189) | 0.3168 (0.0855–0.7103) |
| `cara_gate` positive count | 64/64 | 64/64 | 64/64 |
| `ctx_gamma` mean (range) | 0.1028 (0.0292–0.1918) | 0.1119 (0.0415–0.2193) | 0.1096 (0.0524–0.2020) |
| `cara_relpos` delta norm (per layer) | 5.68–9.00 | 5.63–10.66 | 5.45–10.12 |
| `cara_relpos` distance-1 column, layers 1–7 (init −0.1037) | +0.263 … +0.530 | +0.257 … +0.501 | +0.260 … +0.469 |
| `vo_Av` norm range | 4.33–5.30 | 4.16–5.60 | 4.09–5.83 |
| `vo_Bv` norm range | 2.04–3.35 | 1.63–3.49 | 1.60–3.60 |
| `vo_Bo` norm range | 2.10–2.95 | 1.84–3.00 | 1.83–3.22 |

`native_tau` init is 8.0, `cara_gate` 0.1, `ctx_gamma` 0.05; `vo_Av/Ao` get random init (norm ~1),
`vo_Bv/Bo` are zero-init; `cara_relpos` distance-1 column starts at −0.1037 (layer mean). After
hard-code warm start, the gates all become positive and grow, the relative-position table develops
strong short-range recency for layers 1–7, and the V/O adapter weights grow substantially—the
network adapts to binary activations by amplifying gates/adapters and strengthening local recency.

## 5. Figures

All figures are generated from training logs (`train.log` train loss and val loss every 500 steps).

| Figure | What it shows |
|---|---|
| `docs/images/warm_start_seed2024.png` | Four seed-2024 warm-start arms (ACT-only and sign/sign, CARA and MHA) plus dotted references: training the hard-code models from scratch. Warm-start curves collapse to the 6.62–6.66 band; from-scratch hard-code curves stay around 7.29–7.35. |
| `docs/images/warm_signsign_s2025.png` | Seed-2025 fully hard warm-start pair (CARA 6.6774, MHA 6.6636) with seed-2024 same-arm curves as dashed references. |
| `docs/images/warm_actsign_seed2024.png` | Seed-2024 ACT=sign-only warm-start pair (CARA 6.6336 vs MHA 6.6246) with the from-scratch CARA hard-activation arm as reference. |
| `docs/images/toy_lm_loss.png` | `examples/toy_lm.py` on CPU: validation loss 3.4697 → 0.0018 in 400 steps (~17 s) on the synthetic hidden-cycle task. |

## 6. Interpretation and caveats

1. **Where CARA wins:** soft-code training, −0.26 nats at −5.95M parameters, replicated on three
   seeds. That is the regime where its code-addressed retrieval works as intended.
2. **What was necessary:** raw CARA v1 (no position prior) was 0.42 nats behind MHA. Fixed ALiBi and
   especially the learnable relative-position table are essential. The `relpos` arm alone is at parity;
   the full stack is clearly better. Position priors therefore sit in the *default* configuration of
   this package.
3. **Where the advantage disappears:** binary activations (`ACT=sign`). With hard codes from scratch
   CARA is worse (+0.068); with a warm start it ties MHA (two-seed mean MHA better by 0.006 nats) with
   fewer parameters. A warm-started MHA is remarkably strong: it improves over its own identity
   checkpoint by ~0.24 nats and nearly reaches CARA's soft-code loss while using only binary codes.
4. **Single-seed caveats:** the identity ablations, the ACT-only warm-start pair, and the hard-code
   decomposition are single-seed. Only the full-stack identity result (3 seeds) and the fully hard
   warm start (2 seeds) were replicated. Differences on the order of 0.01 nats should not be treated
   as reliable.
5. **Scale:** one small base model, 5000 steps, one corpus mixture. Larger models, longer training,
   and real semantic hash codes (e.g. HSH-64) instead of random hash bits are open directions.
   Random hash-code heads are a dilution (7.3843 vs 7.3124 for learned `param` keys).

## 7. Reproducing

- Clone [Cabinet_BNN](https://github.com/Sauomore/Cabinet_BNN), install this package
  (`pip install "git+https://github.com/Sauomore/CARA-Attention.git"`), then `pip install -r requirements.txt`.
- Use `scripts/08_train_lm.py` with the protocol above; CARA is enabled by `--attn-native CARA` and
  configured by the `--attn-cara-*` / `--attn-native-temp` flags (see `--help`). Warm start uses
  `--init-from <identity checkpoint>` plus `--act-mode sign --code-mode sign` (and `--seed 2025` for
  the replication).
- The code-level parity between the standalone package and the original in-BNN implementation is
  verified by `tests/run_tests.py` here and by BNN's `scripts/selftest_attn_cara*.py`; see the main
  README's compatibility section.

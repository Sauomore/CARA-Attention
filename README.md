# CARA-Attention · Code-Addressed Retrieval Attention

**English** | [Chinese](README.zh.md)

> **CARA** (Code-Addressed Retrieval Attention) is a drop-in causal self-attention layer whose
> **keys are token codes**, not projections of learned key matrices. Queries come from a single
> shared `W_Q` (or are the token's own code in `static` mode); values are hidden-state head slices.
> There are no global `W_K / W_V / W_O` matrices — only `W_Q`, a per-head temperature `τ`, a per-head
> output gate and a few small optional low-rank modules.
>
> This repository is the **standalone PyTorch implementation** (the only hard dependency is `torch`).
> It is also the CARA backend of [Cabinet_BNN](https://github.com/Sauomore/Cabinet_BNN): extracted
> bit-for-bit identically, and existing checkpoints load unchanged.

> **Technical report (paper format, no author byline, two language editions):** English edition [paper/CARA_Technical_Report.pdf](paper/CARA_Technical_Report.pdf) · Chinese edition [paper/CARA_Technical_Report.zh.pdf](paper/CARA_Technical_Report.zh.pdf) — abstract, related work, method, experiments (soft codes, hard codes, warm start), discussion, limitations and references. Entry-by-entry reference-verification checklist: [English](paper/REFERENCES.md) · [Chinese](paper/REFERENCES.zh.md).

<p align="center">
  <img src="docs/images/warm_start_seed2024.png" alt="CARA soft-to-hard warm-start loss curves (seed 2024)" width="92%">
</p>

## Highlights (TL;DR)

| | Standard MHA | CARA (full stack) |
|---|---|---|
| Global projections | `W_Q, W_K, W_V, W_O` (`d×d` each) | **only `W_Q`** (`d → H·64`); no `W_K/W_V/W_O` |
| Keys | learned `W_K x` | token-code directions: `±1` spins `s = 2b − 1` of a 64-bit hash code, or L2-normalized learnable `param_shadow`; optional low-rank context residual |
| Values | learned `W_V x` | hidden-state head slices (optional low-rank `B_v A_v` adapter) |
| Position | RoPE / none | optional ALiBi slopes (fixed/learned) and a per-head learnable relative-position table `cara_relpos` |
| Output | `W_O · att @ V` | per-head gate `gate_h · (att @ V)_h` (optional low-rank `B_o A_o` adapter) |
| Base-scale parameter count (8 layers × 8 heads × d=512) | 40,477,184 | **34,529,984 (−5.95M, −14.7%)** |
| Val loss after 5000 steps, identity/identity (soft codes), seed 2024 | 6.8960 | **6.6362 (−0.2598)** |
| Seed replication | 6.8960 / 6.9004 | **6.6362 / 6.6521 / 6.6225** (mean 6.6369 ± 0.0148) |
| Hard codes from scratch (`ACT=sign, CODE=sign`) | **7.2864** | 7.3546 (+0.0682, worse) |
| Hard codes with soft→hard warm start (seed 2024 / 2025) | 6.6569 / **6.6636** | **6.6544** / 6.6774 (two-seed mean: CARA +0.0056, tied) |

**One-sentence conclusion.** On the small Cabinet_BNN research model, CARA trained with soft codes
(identity activations and code bits) matches or beats standard MHA by ~0.26 nats of validation loss
with **5.95M fewer parameters**, replicated across three seeds. That advantage **does not** transfer
to hard binary codes (`ACT=sign, CODE=sign`): training from scratch is 0.068 nats worse, and a
**soft-to-hard warm start** closes the gap to a **tie** (two seeds: CARA −0.0026 and +0.0138 nats
vs. MHA; mean MHA marginally lower by 0.0056 nats), while keeping the parameter advantage.

> ⚠️ Scope: all numbers are from one small research setup (`d_model=512`, 8 layers, 8 heads,
> 34–40M parameters; small mixed corpus; 5000 steps; a single RTX 4060 Laptop 8GB, ~17–24 min per
> arm). This is not a large-LLM benchmark or a claim of SOTA. Most ablation arms are single-seed;
> differences around 0.01 nats are seed-noise scale. Full tables, curves and caveats:
> [docs/RESULTS.md](docs/RESULTS.md).

## Install

Python ≥ 3.10, PyTorch ≥ 2.1 (tested: Python 3.11.9, torch 2.5.1).

```bash
pip install "git+https://github.com/Sauomore/CARA-Attention.git"
# or from a clone:
git clone https://github.com/Sauomore/CARA-Attention.git
cd CARA-Attention && pip install -e .
# optional extras: pip install -e ".[test]" (pytest) / ".[viz]" (matplotlib)
```

## Quick start

```python
import torch
from cara_attention import CaraAttention, CaraCodeTable

V, d, H = 128, 128, 4
table = CaraCodeTable(V)                              # random 64-bit hash codes + learnable (V,64) param_shadow
attn = CaraAttention(d, H, code_table=table)          # defaults = full-stack configuration

x = torch.randn(2, 16, d, requires_grad=True)
ids = torch.randint(0, V, (2, 16))                    # token ids (required: keys come from codes)
out, cache = attn(x, token_ids=ids)                   # out (2,16,d); cache is None (no KV cache yet)
out.pow(2).mean().backward()                          # gradients reach wq/tau/gate/ctx/relpos/vo/param_shadow
```

- The code table is stored as a **reference, not a submodule** (it is not duplicated in `state_dict`);
  you own it and are responsible for moving it to the right device.
- `CaraAttention` returns `(out, None)` so existing callers can unpack `out, new_cache = attn(...)`.
  **KV cache is not supported yet** — passing `kv_cache` raises `RuntimeError`.
- Defaults are the **recommended full-stack** configuration (`keys="param"`, `temp=8.0`, `gate=0.1`,
  `key_ctx=True(rank 8, γ=0.05)`, `relpos=True(max 256, init alibi)`, `vo_rank=16`). For the original
  CARA v1 layout (`keys="mix"`, `temp=4.0`, everything else off) use
  `CaraConfig.legacy().build(d, H, code_table=table)`.
- Toy end-to-end LM (CPU, seconds, saves a loss curve): `python examples/toy_lm.py`.

<p align="center">
  <img src="docs/images/toy_lm_loss.png" alt="Toy CARA LM loss curve" width="72%">
</p>

## How it works

With hidden states `x ∈ R^{B×L×d}`, token ids `ids`, `H` heads and value dimension `D = d/H`, the
code/query space is always 64-dimensional (regardless of `D`):

<p align="center">
  <img src="docs/images/architecture.png" alt="CARA architecture" width="96%">
</p>

<p align="center"><sub>CARA layer overview (head h): code table → key directions (with optional context-key residual); shared <code>W_Q</code> → per-head queries; position bias → causal attention → hidden-state head slices as values (optional V/O adapters and output gate). No <code>W_K/W_V/W_O</code>. See Figure 1 and Section 3.5 of the technical report for parameter counts.</sub></p>

```
hash key:   s_k = 2·b_k − 1 ∈ {−1,+1},  k_hash = s/8,     ⟨s_a, s_b⟩ = 64 − 2·d_H(a,b)
param key:  k_param[t] = normalize(param_shadow[t])

q_{h,i} = normalize(W_Q x_i[h-th 64-d block])              (or the token's own code direction if keys="static")
logits_{h,i,j} = τ_h · ⟨q_{h,i}, k_{h,j}⟩
               + [alibi]  slope_h · (j − i)                (fixed: m0·ratio^h; learned: softplus(raw_h))
               + [relpos] table[h, clamp(i−j, 0, rel_max−1)]
att = softmax( masked_fill(logits, j > i, −inf) )          (nan_to_num after softmax; then dropout)
v_{h,j} = x_j[h-th D-slice]   (+ [vo] B_v,h (A_v x_j))
out_{h,i} = gate_h · Σ_j att_{h,i,j} v_{h,j}
out_i = concat_h out_{h,i}     (+ [vo] B_o (A_o out_i))
```

- `keys`: `"hash"` / `"param"` / `"mix"` (first `H//2` heads hash, rest param) / `"static"` (same head
  split, no `W_Q`; queries are the token's own code directions).
- ALiBi and `relpos` biases are added **before** the causal mask (masked future entries are discarded);
  when both are enabled their terms are added together.
- `ctx` residual: `k ← normalize(k + γ_h · (x Aᵀ) B_h)` with `A (r,d)`, `B (H,r,64)`, `γ (H,)`.
- Optional parameters are initialized from **local CPU generators** (`seed = 20261224 + layer_idx·1009 + kind`;
  kinds: ctx_A=1, ctx_B=2, vo_Av=3, vo_Ao=4), never consuming the global RNG. Turning optional modules
  on/off therefore leaves `wq`, embeddings and all other weights identical at a fixed seed.
- `vo_Bv` and `vo_Bo` are zero-initialized, so enabling the V/O adapters is an exact identity at init.
- `relpos` with `relpos_init="alibi"` initializes to the ALiBi table `−(m0·ratio^h)·d` (float64 → float32),
  which makes it numerically equivalent to `alibi="fixed"` before training (verified in tests).

### Configuration

| Argument | Default | Meaning |
|---|---|---|
| `keys` | `"param"` | `"mix"` / `"hash"` / `"param"` / `"static"` (token-code key type; `hash` spins use full 64 bits) |
| `temp` | `8.0` | initial per-head temperature `native_tau (H,)` |
| `alibi` | `"off"` | `"off"` / `"fixed"` (non-persistent buffer, 0 params) / `"learned"` (`cara_alibi_raw (H,)`) |
| `alibi_m0`, `alibi_ratio` | `0.30`, `0.65` | ALiBi slope `m0·ratio^h`; also used for `relpos` alibi init |
| `gate` | `0.1` | if > 0, per-head `cara_gate (H,)` initialized to this value; ≤ 0 disables |
| `key_ctx` | `True` | if True and `keys != "static"`, builds `ctx_A (r,d)`, `ctx_B (H,r,64)`, `ctx_gamma (H,)`; ignored for `static` |
| `key_rank`, `key_gamma` | `8`, `0.05` | context-key rank `r` (≥1) and γ init |
| `relpos` | `True` | if True, builds learnable `cara_relpos (H, rel_max)` |
| `relpos_max`, `relpos_init` | `256`, `"alibi"` | table width (≥1) and init `"alibi"` or `"zero"` |
| `vo_rank` | `16` | if > 0, builds `vo_Av (r,d)`, `vo_Bv (H,D,r)`, `vo_Ao (r,d)`, `vo_Bo (d,r)`; `0` disables; `<0` raises |
| `layer_idx` | `0` | selects the local-generator stream for ctx/vo init |
| `dropout` | `0.0` | dropout on attention weights |

`CaraConfig` is the same set of switches as an immutable dataclass (`CaraConfig.recommended()` = defaults,
`CaraConfig.legacy()` = `keys="mix", temp=4.0, gate=0.0, key_ctx=False, relpos=False, vo_rank=0, alibi="off"`).
`CaraConfig.build(d_model, n_heads, code_table, dropout=0.0, layer_idx=0)` constructs the layer.

**CodeProvider protocol** — `code_table` is any object with:

- `hash_code`: `int64` tensor `(V,)`; bit `k` of the low 64 bits is `(hash_code >> k) & 1` (two's-complement
  representation for negative int64, including the sign bit);
- `param_shadow`: float Parameter `(V, 64)`; L2-normalized on use (`eps=1e-8`), must be 64 columns.

Cabinet_BNN's `WeightCodeTable` already satisfies this protocol. Standalone users can use
`CaraCodeTable(V, seed=0)` (full 64-bit random hash codes + `N(0,0.02)` param directions; `set_hash_codes`
to inject trained codes) or any duck-typed provider. Public helpers: `hash_to_spin(hash_code)`,
`param_directions(param_shadow)`.

## Verification results (including negative results)

All numbers: validation cross-entropy in nats/token (lower is better) on Cabinet_BNN. Protocol: `base`
preset (`d_model=512`, 8 layers, 8 heads, `ctx=256`), `k_basis=8`, `rank=32`, `ffn_mode="code"`, batch
`8×1`, 5000 steps, warmup 100, `lr=3e-4` cosine, `wd=0.1`, clip 1.0, fp16, seed 2024, `corpus_mixed`.

### A. Training from scratch with identity/identity (soft codes)

| Arm | Change | Trainable params | Val loss | vs MHA 6.8960 |
|---|---|---:|---:|---:|
| Standard MHA | 4 global projections per layer | 40,477,184 | **6.8960** | — |
| CARA v1 `static` | no `W_Q` (deliberate lower bound) | 32,088,640 | 7.4339 | +0.5379 |
| CARA v1 `hash` | all hash heads (random codes) | 34,185,792 | 7.3843 | +0.4883 |
| CARA v1 `mix` | half hash / half param | 34,185,792 | 7.3202 | +0.4242 |
| CARA v1 `param` | all param heads | 34,185,792 | 7.3124 | +0.4164 |
| + `alibi="fixed"` | fixed ALiBi slopes (0 params) | 34,185,792 | 6.9196 | +0.0236 |
| + `gate=0.1` | per-head output gate | 34,185,856 | 7.0842 | +0.1882 |
| + `key_ctx` (r=8) | low-rank context keys | 34,251,392 | 7.1481 | +0.2521 |
| + `vo_rank=16` | low-rank V/O adapters | 34,447,936 | 7.2438 | +0.3478 |
| + `relpos` (max 256, init alibi) | learnable relative positions | 34,202,176 | 6.8877 | **−0.0083** |
| + `relpos` + `gate=0.1` | position + gate | 34,202,240 | 6.7748 | **−0.1212** |
| **Full stack** `relpos + gate + key_ctx + vo` | final CARA | 34,529,984 | **6.6362** | **−0.2598** |

Reading: raw CARA v1 is 0.42 nats *worse* than MHA. **Position priors are the largest single fix**
(−0.42), after which gate, context keys and V/O adapters stack up to −0.26. `relpos` alone reaches
parity (−0.008); the full stack goes clearly below MHA.

<p align="center">
  <img src="docs/images/ablation_ladder.png" alt="Soft-code ablation ladder" width="88%">
</p>

<p align="center"><sub>Soft-code ablation ladder (identity/identity, base model, seed 2024): grey = v1 key types; blue = one option added to v1 <code>param</code>; teal/violet = position priors and combinations; green star = full stack. Red dashed line: MHA 6.8960.</sub></p>

### B. Seed replication (full stack, identity/identity)

| seed | CARA full stack | MHA identity |
|---:|---:|---:|
| 2024 | 6.6362 | 6.8960 |
| 2025 | 6.6521 | 6.9004 |
| 2026 | 6.6225 | (not run) |
| **mean ± sd** | **6.6369 ± 0.0148** | — |

All three CARA seeds land at or below the MHA control value; on both seeds with matched MHA controls
the soft-code advantage is −0.248 to −0.260 nats, larger than the seed spread (sd 0.0148).

### C. Hard binary codes from scratch — negative result

| Mode | MHA | CARA full stack | CARA − MHA |
|---|---:|---:|---:|
| `ACT=identity, CODE=identity` (soft) | 6.8960 | 6.6362 | **−0.2598** |
| `ACT=identity, CODE=sign` | 6.8975 | 6.8648 | −0.0327 |
| `ACT=sign, CODE=identity` | ~7.176 (older baseline) | 7.2422 | +0.0661 |
| `ACT=sign, CODE=sign` (fully hard) | **7.2864** | 7.3546 | **+0.0682** |

The binary **activation** (`ACT=sign`) is the main cost. With fully hard codes from scratch CARA is
0.068 nats worse than MHA; the soft-code advantage does not survive.

### D. Soft→hard warm start — closing the gap to a tie

Continue for 5000 fresh steps from a trained identity/identity checkpoint (`--init-from`, missing 0 /
unexpected 0 keys; optimizer and step counter reset), switching to the target mode:

| Start → target | Arm | Start val | Final val | Δ vs start | Same-wave CARA − MHA |
|---|---|---:|---:|---:|---:|
| seed 2024: `identity/identity → ACT=sign, CODE=identity` | MHA warm | 6.8960 | 6.6246 | −0.2714 | — |
| | CARA full stack warm | 6.6362 | 6.6336 | −0.0026 | **+0.0090** (slightly worse) |
| seed 2024: `identity/identity → ACT=sign, CODE=sign` | MHA warm | 6.8960 | 6.6569 | −0.2391 | — |
| | CARA full stack warm | 6.6362 | **6.6544** | +0.0182 | **−0.0026** (slightly better) |
| seed 2025: `identity/identity → ACT=sign, CODE=sign` | MHA warm | 6.9004 | **6.6636** | −0.2368 | — |
| | CARA full stack warm | 6.6521 | 6.6774 | +0.0253 | **+0.0138** (worse) |

**Two-seed summary (fully hard sign/sign warm start):** CARA mean **6.6659**, MHA mean **6.6603** →
CARA is on average **+0.0056 nats** higher (MHA marginally better; practically a tie, with the sign
of the difference flipping between seeds). Warm start recovers about 0.63–0.70 nats for CARA and
0.55–0.63 for MHA relative to hard-code training from scratch.

<p align="center">
  <img src="docs/images/regime_summary.png" alt="CARA vs MHA validation loss across regimes" width="92%">
</p>

<p align="center"><sub>CARA full stack vs standard MHA across soft-code training, hard-code training from scratch and soft→hard warm start (lower is better; Δ = CARA − MHA).</sub></p>

<p align="center">
  <img src="docs/images/warm_signsign_s2025.png" alt="seed 2025 warm-start sign/sign loss curves" width="92%">
</p>

Post-warm-start weight probes (CARA): `native_tau` ≈ 8.24–8.30; all 64 `cara_gate` values become
positive and grow from 0.1 to mean ~0.32–0.43 (max 0.77); `ctx_gamma` mean ~0.10–0.11; `cara_relpos`
learns a clear short-range recency structure (distance 1 column of layers 1–7 moves from −0.104 to
+0.26 … +0.53); V/O adapter norms grow.

**Honest conclusions**

1. CARA's value: with **soft codes** it beats an equal-size standard MHA by ~0.26 nats while using
   **5.95M fewer parameters** (−14.7%), replicated on three seeds, with no global `W_K/W_V/W_O`.
2. Raw v1 CARA (no position prior) is much worse than MHA; **position priors** (learnable relative
   table or ALiBi) are essential for it to be competitive.
3. Under **hard binary codes** from scratch CARA loses (+0.068); a **soft→hard warm start** reaches
   parity (two-seed mean MHA better by 0.006 nats) and keeps the parameter advantage. Do not claim
   CARA is better than MHA under hard codes.
4. Everything is on one small base model and budget (5000 steps, 8 layers, d=512); larger-scale
   behavior is untested. More seeds, larger models and longer training are natural next steps.

## Using it from Cabinet_BNN

```bash
pip install "git+https://github.com/Sauomore/CARA-Attention.git"
pip install -r requirements.txt      # Cabinet_BNN; the CARA package is also noted there
```

- `cabinet_bnn/bnn/attention.py` keeps the `ATTN_CARA_*` / `ATTN_NATIVE_TEMP` module globals (same
  names and defaults, used by existing CLI scripts and selftests). `make_cara_attention(...)` maps them
  explicitly to `CaraAttention` arguments; `CodeTransformerBlock` uses `CaraAttention` directly when
  `ATTN_NATIVE == "CARA"`.
- The attention submodule is still `blocks[i].attn`, so `state_dict` keys remain
  `blocks.N.attn.wq.weight`, `…native_tau`, `…cara_gate`, `…ctx_A`, `…cara_relpos`, `…vo_Av`, etc.
  Old checkpoints load with `load_state_dict(..., strict=True)` (0 missing, 0 unexpected).
- CLI example: `python scripts/08_train_lm.py --attn-native CARA --attn-cara-keys param --attn-native-temp 8.0 --attn-cara-gate 0.1 --attn-cara-key-ctx --attn-cara-relpos --attn-cara-vo-rank 16 …`;
  generation/serving scripts restore the globals from checkpoint `args` and use the new implementation
  automatically.
- Non-CARA modes work without this package installed; constructing CARA without it raises an
  `ImportError` with the install command. Directly constructing BNN's `CausalSelfAttention` while
  `ATTN_NATIVE="CARA"` raises a migration `RuntimeError` (use `CaraAttention` / `make_cara_attention` /
  `build_transformer`).

**Compatibility evidence (before vs. after extraction in Cabinet_BNN):** for 7 fixed-seed configs
(full stack, legacy default `mix/4.0/all off`, `static`, `alibi="learned"`, `alibi="fixed"+relpos`,
native B, standard MHA), `state_dict` keys/order/dtypes/shapes/values, `named_parameters`, logits,
attention outputs and `_cara_codes` are **bitwise identical** (715 compared nodes, 0 mismatches);
BNN's three CARA selftests pass (47 / 81 / 73 items), all other BNN selftests pass, and 9 real trained
checkpoints (full-stack s2024/s2025/s2026, warm-start, v1 legacy param/static, v2 alibi, MHA
identity/warm) load strictly with 0 missing/unexpected and produce finite deterministic logits with
working gradients.

**Differences to be aware of**

1. Standalone defaults are the **full-stack recommended** config; BNN's global defaults are the legacy
   v1 config. This is intentional; BNN always passes its globals explicitly.
2. `CausalSelfAttention` in BNN no longer accepts `ATTN_NATIVE="CARA"` direct construction (raises
   `RuntimeError` pointing to the package); normal `build_transformer` paths are unaffected.
3. Small clarifications added in the standalone package: clear `ValueError` for `code_table=None`,
   wrong `param_shadow` width, non-64 code dim, non-divisible `d_model`; code-table tensors are moved
   to `ids.device` if needed (no-op when already there). Error messages keep legacy keywords
   (`ATTN_CARA_VO_RANK`, `CARA key_ctx`, `KV cache`, …).

## Known limitations

- **No KV cache**: full-sequence recomputation every forward; `kv_cache is not None` raises
  `RuntimeError("ATTN_NATIVE(CARA) 暂不支持 KV cache")`. Autoregressive generation recomputes prefixes.
- **`token_ids` required** (`AssertionError` if `None`). With `key_ctx=True` (and `keys != "static"`)
  `token_ids.shape[1]` must equal the query length `L`, otherwise `ValueError`; with `key_ctx=False`
  or `static`, longer id sequences are truncated to the last `L` (legacy behaviour).
- **64-dimensional code space only**; `param_shadow` must have 64 columns.
- **Hash codes are random by default**: no semantic code table (HSH-64) is bundled. Random hash heads
  dilute quality (verified: `hash` 7.3843 vs `param` 7.3124); inject semantic codes or use `param` keys.
- **The code table is not owned by the attention module** (referenced via `object.__setattr__`, not
  registered; avoids duplicate `state_dict` keys). Move it to the device and put it in your optimizer
  yourself if you train it.
- **Pure PyTorch, no fused kernel** (dense `L×L` scores/softmax); positional terms are added to the full
  matrix before masking. Fine for the small-scale experiments here.
- `static` + `key_ctx=True` silently ignores `key_ctx` (no `ctx_*` built; no warning in the standalone
  package; BNN prints a notice).
- Tests/parity are CPU float32; CUDA/fp16/bf16 paths were exercised by actual BNN training runs but not
  itemised in this repo's GPU test suite; `torch.compile`, gradient checkpointing, sequence parallelism
  are untested.
- Empirical claims are limited to the single small base model / budget described above.

## Repository layout and tests

```
cara_attention/
  __init__.py    exports: CaraAttention, CaraConfig, CaraCodeTable, hash_to_spin, param_directions, …
  attention.py   CaraAttention (params, local init, _cara_codes, _cara_forward, forward)
  codes.py       CaraCodeTable, hash_to_spin, param_directions, CODE_DIM
  config.py      CaraConfig (recommended / legacy / build)
tests/
  run_tests.py   dependency-free runner; tests are also pytest-compatible
  test_codes.py       bit↔spin, Hamming identity, sign bit, code table
  test_attention.py   structure, init/RNG, forward vs manual math, causality, switches, errors, grads
  test_lm_e2e.py      tiny CARA LM end-to-end training
examples/toy_lm.py    CPU toy LM demo with optional loss plot
docs/RESULTS.md       detailed results, tables and plots
docs/images/          architecture, ablation ladder, regime summary, loss curves, toy curve (all labels English)
paper/CARA_Technical_Report.pdf      technical report, English edition (14 pages, no author byline)
paper/CARA_Technical_Report.zh.pdf   technical report, Chinese edition (15 pages, no author byline)
paper/REFERENCES.md                  reference-verification checklist, English edition
paper/REFERENCES.zh.md               reference-verification checklist, Chinese edition
paper/reference_verification.json    machine-readable verification record (English)
paper/reference_verification.zh.json machine-readable verification record (Chinese)
```

```bash
python tests/run_tests.py     # 31 tests, ~6 s on CPU
# or: pytest -q tests
python examples/toy_lm.py     # ~17 s on CPU; val loss 3.47 -> 0.002 on the synthetic cycle task
```

Coverage includes: `s = 2b − 1` and `⟨s_a,s_b⟩ = 64 − 2 d_H` (including bit 63), full 64-bit random code
generation, unit-norm param codes, `CaraCodeTable` reproducibility, every switch's parameter name /
shape / init / local-RNG stream, "unused options register nothing", default = full stack, legacy = v1,
per-head manual attention equivalence for `mix/param/hash/static`, `relpos` alibi init ≡ fixed ALiBi,
causality, gate/ctx/vo semantics (zero-init identities, nonzero behavior, gradients), `_cara_codes`,
`token_ids` length validation, error branches, state-dict prefix `attn.` + strict reload, and
end-to-end training of a tiny LM.

## Citation and license

- License: [MIT](LICENSE) © 2026 Sauomore.
- Research prototype code. If you use it, please cite:

```bibtex
@software{cara_attention_2026,
  author  = {Sauomore},
  title   = {CARA-Attention: Code-Addressed Retrieval Attention},
  year    = {2026},
  url     = {https://github.com/Sauomore/CARA-Attention},
  license = {MIT}
}
```

Experiments and training pipeline live in [Cabinet_BNN](https://github.com/Sauomore/Cabinet_BNN);
this package is its CARA attention backend.

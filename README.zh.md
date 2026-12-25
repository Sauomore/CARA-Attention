# CARA-Attention · 码寻址检索注意力

**中文** ｜ [English](README.md)

> **CARA**（Code-Addressed Retrieval Attention，码寻址检索注意力）是一层可独立使用的因果自注意力：
> 查询由隐状态投影得到（或直接取 token 自身的码），**键是 token 的「码」而不是可学习权重矩阵的投影**，
> 值是隐状态的头切片。没有全局 `W_K / W_V / W_O`，只有共享的 `W_Q`、每头温度 `τ` 和少量可选低秩模块。
>
> 本仓库是 CARA 的**独立实现**（PyTorch，零依赖除 `torch` 外）。它同时是
> [Cabinet_BNN](https://github.com/Sauomore/Cabinet_BNN) 的 CARA 后端：从 Cabinet_BNN 抽出后
> 两者数值逐位一致、旧 checkpoint 可直接加载。

> **技术报告（中英两版，论文格式，无作者署名）：** English edition [paper/CARA_Technical_Report.pdf](paper/CARA_Technical_Report.pdf) · 中文版 [paper/CARA_Technical_Report.zh.pdf](paper/CARA_Technical_Report.zh.pdf)——摘要、相关工作、方法、实验（软码 / 硬码 / 暖启动）、讨论、局限、参考文献与核验说明。参考文献逐条核验清单：[English](paper/REFERENCES.md) · [中文](paper/REFERENCES.zh.md)。

<p align="center">
  <img src="docs/images/warm_start_seed2024.png" alt="CARA 软→硬暖启动损失曲线（seed 2024）" width="92%">
</p>

---

## 目录

- [技术报告（English edition PDF）](paper/CARA_Technical_Report.pdf) · [中文版 PDF](paper/CARA_Technical_Report.zh.pdf)
- [亮点（TL;DR）](#亮点tldr)
- [安装](#安装)
- [30 秒上手](#30-秒上手)
- [机制：CARA 做了什么](#机制cara-做了什么)
- [配置项与参数量](#配置项与参数量)
- [验证结果（含负结果）](#验证结果含负结果)
- [在 Cabinet_BNN 中使用](#在-cabinet_bnn-中使用)
- [与 Cabinet_BNN 的边界、兼容性](#与-cabinet_bnn-的边界兼容性)
- [已知限制](#已知限制)
- [仓库结构、自检](#仓库结构自检)
- [引用与许可](#引用与许可)

---

## 亮点（TL;DR）

| | 标准多头注意力 MHA | CARA（全栈配置） |
|---|---|---|
| 全局投影 | `W_Q, W_K, W_V, W_O`（各 `d×d`） | **仅 `W_Q`**（`d → H·64`）；无 `W_K/W_V/W_O` |
| 键 `K` | learned `W_K x` | token 码方向：`±1` 位码 `s = 2b − 1` 的 L2 方向、或可学习 `param_shadow` 的单位方向；可加低秩上下文残差 |
| 值 `V` | learned `W_V x` | 隐状态按头切片（可加低秩 `B_v A_v` 旁路） |
| 位置 | RoPE / 可忽略 | 可选 ALiBi 斜率（固定/可学）与每头可学相对位置查表 `cara_relpos` |
| 输出 | `W_O · att @ V` | 每头标量门控 `gate_h · (att @ V)_h`（可加低秩 `B_o A_o` 旁路） |
| base 规模（8 层 × 8 头 × d=512）总参数 | 40,477,184 | **34,529,984（少 5.95M，−14.7%）** |
| 5000 步验证损失（identity/identity，seed 2024） | 6.8960 | **6.6362（−0.2598）** |
| 三 seed 复验 | 6.8960 / 6.9004 | **6.6362 / 6.6521 / 6.6225**（均值 6.6369 ± 0.0148） |
| 完整硬码 `ACT=sign,CODE=sign` 从头训 | **7.2864** | 7.3546（+0.0682，更差） |
| 完整硬码 + 软→硬暖启动（seed 2024 / 2025） | 6.6569 / **6.6636** | **6.6544** / 6.6774（两 seed 平均 +0.0056，打平） |

**一句话结论**：在 Cabinet_BNN 的小型研究模型上，CARA 在软码（identity）训练下用少 5.95M 参数取得 0.26 nats 的验证损失优势，并在三个 seed 上复现；但该优势**没有**迁移到二值激活 + 硬码（`ACT=sign, CODE=sign`）训练。硬码下从零训练更差 0.068；用「先软后硬」暖启动后差距被抹平到**打平**（两 seed 互有胜负，均值 MHA 微优 0.0056 nats），同时保留少 5.95M 参数的结构优势。详见[验证结果](#验证结果含负结果)。

> ⚠️ 适用范围：所有数字来自同一个小型研究底座（`d_model=512`、8 层、8 头，约 3400–4000 万参数；混合小语料；5000 步；单张 RTX 4060 Laptop 8GB；约 17–24 分钟/臂）。这不是大模型上 LLM 基准的 SOTA 声明；很多消融臂只跑了单个 seed，差距在 0.01 量级时属噪声范围。请按「小规模、可复现的机理证据」来读。

---

## 安装

需要 Python ≥ 3.10、PyTorch ≥ 2.1（实测：Python 3.11.9、torch 2.5.1）。

```bash
# 直接从 GitHub 安装（推荐）
pip install "git+https://github.com/Sauomore/CARA-Attention.git"

# 或克隆后本地可编辑安装（开发用）
git clone https://github.com/Sauomore/CARA-Attention.git
cd CARA-Attention
pip install -e .
```

唯一硬依赖是 `torch`。可选依赖：

```bash
pip install -e ".[test]"   # pytest（不安装也可用 python tests/run_tests.py 跑内置自检）
pip install -e ".[viz]"    # matplotlib：examples/toy_lm.py 画损失曲线
```

```python
import cara_attention
print(cara_attention.__version__)   # 0.1.0
```

---

## 30 秒上手

```python
import torch
import torch.nn.functional as F
from cara_attention import CaraAttention, CaraCodeTable

V, d, H = 128, 128, 4
table = CaraCodeTable(V)                                   # 随机 token 码表（hash_code (V,) int64 + param_shadow (V,64)）
attn = CaraAttention(d, H, code_table=table)               # 默认 = 全栈配置（推荐）

x = torch.randn(2, 16, d, requires_grad=True)              # 隐状态 (B, L, d)
ids = torch.randint(0, V, (2, 16))                         # token 索引 (B, L)
out, cache = attn(x, token_ids=ids)                        # out: (2,16,d)   cache: None（暂无 KV cache）
loss = out.pow(2).mean()
loss.backward()                                            # wq / native_tau / 门控 / ctx / relpos / vo / param_shadow 都有梯度
print(out.shape, cache, float(loss))
```

要点：

- **必须传 `token_ids`**（键来自 token 码）。`ids` 的设备须与 `x` 一致（码表可在 CPU，内部会 `.to(ids.device)`；训练时建议把码表一起放到设备上）。
- `CaraAttention` 返回 `(out, None)`，方便与标准注意力 `out, new_cache = attn(...)` 的调用方式互换。**目前不支持 KV cache**，传 `kv_cache` 会抛 `RuntimeError`。
- 码表 `code_table` 是**只读引用、不注册为子模块**：它的参数（例如 `param_shadow`）由你持有的 `CaraCodeTable` / `WeightCodeTable` 管理；在 `CaraAttention` 上调用 `.to(device)` 不会移动码表，需要你自己 `table.to(device)`。
- 想复现旧的 v1 默认行为（`keys="mix"`、`temp=4.0`、其余模块全关）：`from cara_attention import CaraConfig; CaraConfig.legacy().build(d, H, code_table=table)`，或显式传 `keys="mix", temp=4.0, gate=0.0, key_ctx=False, relpos=False, vo_rank=0`。
- 最小可训练语言模型示例（合成序列，CPU 数十秒，含损失曲线）：`python examples/toy_lm.py`。

---

## 机制：CARA 做了什么

设隐状态 `x ∈ R^{B×L×d}`、token 索引 `ids ∈ Z^{B×L}`、头数 `H`、每头值维度 `D = d/H`。CARA 固定每头的码空间为 **64 维**（`d` 不必等于 `H·64`，例如 `d=128, H=4` 时 `D=32`，查询仍投到 4×64 维）。

<p align="center">
  <img src="docs/images/architecture.png" alt="CARA 架构图" width="96%">
</p>

<p align="center"><sub>CARA 单层结构（头 h）：码表 → 键方向（可选上下文键残差）；共享 <code>W_Q</code> → 每头查询；位置偏置 → 因果注意力 → 隐状态头切片作为值（可选 V/O 旁路、输出门）。无 <code>W_K/W_V/W_O</code>。参数见论文图 1 与第 3.5 节。</sub></p>

### 1. 键：来自 token 码的方向

- **hash 键**：低 64 位整数码 `h` 的第 `k` 位 `b_k ∈ {0,1}` 编成 `s_k = 2·b_k − 1 ∈ {−1,+1}`，归一化方向 `s/‖s‖ = s/8`。内积满足

  ```
  ⟨s_a, s_b⟩ = 64 − 2·d_H(a, b)        （d_H = 低 64 位的 Hamming 距离）
  ```

- **param 键**：`param_shadow[t] ∈ R^64` 经 L2 归一化的单位方向，可随任务训练。
- `keys` 决定每个头用哪种键：
  - `"hash"`：所有头用 hash 方向；`"param"`：所有头用 param 方向；
  - `"mix"`：前 `H//2` 个头 hash、其余 param；
  - `"static"`：同 `"mix"` 的头分配，但**没有 `W_Q`**——查询直接取该 token 自己的码方向（hash 头用 hash 方向、param 头用 param 方向，零查询参数）。

> 随机 hash 码只是随机符号（等价于随机调制），没有语义；要有意义需注入语义码表（例如 HSH-64）。实验里可训练 `param` 键（7.3124）优于 `mix`(7.3202)、`hash`(7.3843) 与 `static`(7.4339)。

### 2. 查询

```
非 static:  q_{h,i} = normalize( W_Q x_i 的第 h 个 64 维块 )        W_Q ∈ R^{d × (H·64)}
static:     q_{h,i} = 该头对应的 token 自身码方向
```

每个头独立 L2 归一化（`eps=1e-8`）。`static` 模式可训练参数只剩 `native_tau`（及可选模块），是严格的消融下界。

### 3. 打分、掩码、输出

```
logits_{h,i,j} = τ_h · ⟨q_{h,i}, k_{h,j}⟩
              + [alibi] slope_h · (j − i)
              + [relpos] table[h, clamp(i−j, 0, rel_max−1)]

att = softmax_j( logits masked_fill(j > i, −inf) )              # 因果掩码；全被掩掉的行 nan_to_num(nan=0)
att = dropout(att)

v_{h,j} = x_j 的第 h 个 D 维切片   (+ [vo] B_v,h · (A_v x_j))
out_{h,i} = gate_h · Σ_j att_{h,i,j} · v_{h,j}
out_i = concat_h(out_{h,i})       (+ [vo] B_o · (A_o · out_i))
```

`τ_h` 是每头可学习温度（`native_tau`，初始 `temp`）；`gate_h` 是每头标量输出门（`cara_gate`，仅当 `gate>0` 时创建）；`[alibi]`、`[relpos]`、`[vo]` 为可选模块。ALiBi 项在**因果掩码之前**加到完整 `L×Lk` 矩阵上（上三角会被掩掉，不影响结果）；`relpos` 表与 ALiBi 同时开启时两项**叠加**。

**参数量直觉**：标准 MHA 每层 `4d² = 1,048,576`（d=512）；CARA 每层只有 `d·H·64 + H = 262,152`（`W_Q` + `τ`），即约 **1/4**。全栈加入 `gate + key_ctx + relpos + vo` 后每层 `305,176`，仍比 MHA 每层少 `743,400`，8 层合计少 `5,947,200`。

### 4. 可选模块一览

| 模块 | 开关（构造参数）| 创建对象（形状；初始化）| 每层参数（d=512,H=8,D=64 时）|
|---|---|---|---|
| 温度 | `temp`（初始 `native_tau`）| `native_tau (H,)`；`fill_(temp)` | 8 |
| 位置·固定 ALiBi | `alibi="fixed"` | 非持久 buffer `cara_alibi_slopes (H,)`；`m0·ratio^h`，float64 算后转 float32 | 0（不进 state_dict）|
| 位置·可学 ALiBi | `alibi="learned"` | `cara_alibi_raw (H,)`；`log(expm1(clamp(m0·ratio^h, min=1e-8)))`，前向 `softplus` | 8 |
| 每头输出门 | `gate > 0` | `cara_gate (H,)`；`fill_(gate)` | 8 |
| 低秩上下文键 | `key_ctx=True` 且 `keys != "static"` | `ctx_A (r,d)`  randn/√d；`ctx_B (H,r,64)` randn/√r；`ctx_gamma (H,)` fill(gamma)。**局部 CPU Generator** | 8,200（r=8：4096+4096+8）|
| 可学相对位置表 | `relpos=True` | `cara_relpos (H, rel_max)`；`init="alibi"` 时为 `−(m0·ratio^h)·d`（float64→float32），`init="zero"` 为 0 | 2,048（rel_max=256）|
| V 旁路 | `vo_rank=r>0` | `vo_Av (r,d)` randn/√d；`vo_Bv (H,D,r)` **零初始化** | 8,192+8,192（r=16）|
| O 旁路 | 同上 | `vo_Ao (r,d)` randn/√d；`vo_Bo (d,r)` **零初始化** | 8,192+8,192（r=16）|

- **零初始化旁路**：`vo_Bv`/`vo_Bo` 为零，所以打开 `vo_rank` 的初始输出与不打开**严格相同**，只会增加可训练容量，不破坏已训权重（可安全加在暖启动 checkpoint 上）。
- **低秩上下文键**：`k ← normalize(k + γ_h · (x Aᵀ) B_h)`，让键能携带隐状态上下文，而不只是静态 token 码。
- **局部 RNG**：`ctx_*` / `vo_Av` / `vo_Ao` 用局部 CPU Generator，种子 `CARA_INIT_SEED + layer_idx·CARA_INIT_STRIDE + kind`（`CARA_INIT_SEED=20261224`、`CARA_INIT_STRIDE=1009`；`kind`：CTX_A=1、CTX_B=2、VO_AV=3、VO_AO=4）。**不消耗全局 RNG**，因此同 seed 下开/关这些模块不会改变 `wq`、`embed` 等其它权重的初值；各层/各用途的初值彼此确定。
- 未启用的模块**不会注册任何属性**（`hasattr(attn, "cara_gate")` 等为 False），`state_dict` 键集合随之变化，旧 checkpoint 仍按子集严格加载。

---

## 配置项与参数量

### 构造参数（`CaraAttention(...)`）

```python
CaraAttention(
    d_model: int, n_heads: int, *,
    code_table=None,                  # 必填：带 hash_code / param_shadow 的码表（见下）
    dropout: float = 0.0,
    keys: str = "param",              # "mix" | "hash" | "param" | "static"
    temp: float = 8.0,                # native_tau 初值
    alibi: str = "off",               # "off" | "fixed" | "learned"
    alibi_m0: float = 0.30, alibi_ratio: float = 0.65,
    gate: float = 0.1,                # >0 才创建每头输出门；<=0 关闭
    key_ctx: bool = True, key_rank: int = 8, key_gamma: float = 0.05,
    relpos: bool = True, relpos_max: int = 256, relpos_init: str = "alibi",   # "alibi" | "zero"
    vo_rank: int = 16,                # >0 才创建 V/O 旁路；0 关闭
    layer_idx: int = 0,               # 决定 ctx/vo 局部 RNG 流
    code_dim: int = 64,               # 目前固定只支持 64
)
```

**默认值 = 全栈配置（v3 full stack）**：`keys="param", temp=8.0, gate=0.1, key_ctx=True(rank 8, γ=0.05), relpos=True(max 256, init alibi), vo_rank=16, alibi="off"`。这也是实验里表现最好的 CARA 配置（6.6362 / 6.6521 / 6.6225）。

`CaraConfig` 是同一组开关的不可变数据类，提供 `CaraConfig.recommended()`（= 默认）与 `CaraConfig.legacy()`（= Cabinet_BNN 旧全局默认：`keys="mix", temp=4.0, gate=0.0, key_ctx=False, relpos=False, vo_rank=0, alibi="off"`），可直接 `CaraConfig.legacy().build(d, H, code_table=table)`。

> ⚠️ **默认值差异（有意为之）**：独立包默认是全栈推荐配置；Cabinet_BNN 内的模块全局量默认值仍是旧版 `mix / 4.0 / 全关`，以保证其大量既有脚本与旧 checkpoint 的行为不变。Cabinet_BNN 构造 `CaraAttention` 时会把全局量**显式**传入；两边等价。复现旧的 v1 结果时请用 `CaraConfig.legacy()`。

### 码表协议（CodeProvider）

`code_table` 可以是任意满足下面两个属性的对象（**鸭子类型**，无需继承）：

| 属性 | 类型 / 形状 | 含义 |
|---|---|---|
| `hash_code` | `int64` 张量 `(V,)`（buffer）| 每 token 一个 64 位码；低 64 位按位取 `b_k = (h >> k) & 1`（对负数 int64 即其二进制补码表示，含符号位）|
| `param_shadow` | 浮点 Parameter `(V, 64)` | 每 token 的连续码方向；前向时 `.float()` 后 L2 归一化（`eps=1e-8`）|

- **Cabinet_BNN 的 `WeightCodeTable` 天然满足该协议**，无需改动。
- 独立使用可用 `CaraCodeTable(vocab_size, code_dim=64, seed=0)`：`hash_code` 为完整 64 位随机整数（由两个 32 位半字拼成，可含符号位，全部 64 位独立随机），`param_shadow` 为 `N(0, 0.02)` 的参数；`table.set_hash_codes(codes)` 可注入外部码。也可 `CaraCodeTable(V)` 后直接 `table.param_shadow.data.copy_(...)` 灌入已训练方向。
- 借助 `hash_to_spin(hash_code)` 可把任意 int64 码转成 `(...,64)` 的 ±1 spin 向量；`param_directions(param_shadow)` 做 L2 归一化。

### 参数量表（base 规模：d=512, H=8, 每头值维度 D=d/H=64；8 层）

| 配置 | 每层参数 | 8 层 + embed/head 等总计（Cabinet_BNN 实测）|
|---|---:|---:|
| 标准 MHA（4 个 `d×d` 投影）| 1,048,576 | 40,477,184 |
| CARA v1 `static`（无 `W_Q`，仅 τ）| 8 | 32,088,640 |
| CARA v1 `mix` / `hash` / `param`（`W_Q`+τ）| 262,152 | 34,185,792 |
| + `alibi="fixed"` | 262,152 | 34,185,792 |
| + `alibi="learned"` / `gate=0.1` | +8 | 34,185,856（gate 臂）|
| + `key_ctx`（r=8）| +8,200 | 34,251,392 |
| + `vo_rank=16` | +32,768 | 34,447,936 |
| + `relpos`（max 256, init alibi）| +2,048 | 34,202,176 |
| + `relpos` + `gate` | +2,056 | 34,202,240 |
| **全栈** `relpos + gate + key_ctx + vo` | **305,176** | **34,529,984** |

（`static` 若同时开 `key_ctx=True` 会被忽略：没有键残差可加，不创建 `ctx_*` 也不报错；`relpos`/`gate`/`vo` 在 `static` 下仍可用。）

---

## 验证结果（含负结果）

所有数字为验证集交叉熵（nats/token，越低越好），来自 Cabinet_BNN 的实验。**统一协议**（除特别注明）：`base` 预设（`d_model=512`、8 层、8 头，`ctx=256`）、`k_basis=8`、`rank=32`、`ffn_mode="code"`、`batch=8×1`、5000 步、`warmup=100`、`lr=3e-4` cosine、`wd=0.1`、`clip=1.0`、fp16、`seed=2024`、`corpus_mixed`；每臂单次运行，除非注明。`ACT=identity, CODE=identity` 表示激活与码位均为连续（软码）——这是 CARA 的「主场」。

### A. 从零训练，identity/identity（软码）——CARA 的消融阶梯

MHA 基线 **6.8960**（40,477,184 参数）。`keys="param"` 为默认起点。

| 臂 | 说明 | 可训练参数 | val loss | vs MHA 6.8960 |
|---|---|---:|---:|---:|
| MHA（标准） | 4 个全局投影 | 40,477,184 | **6.8960** | — |
| CARA v1 `static` | 无 `W_Q`（刻意的下界） | 32,088,640 | 7.4339 | +0.5379 |
| CARA v1 `hash` | 全 hash 头（随机码） | 34,185,792 | 7.3843 | +0.4883 |
| CARA v1 `mix` | 半 hash / 半 param | 34,185,792 | 7.3202 | +0.4242 |
| CARA v1 `param` | 全 param 头（可训练码方向） | 34,185,792 | 7.3124 | +0.4164 |
| + `alibi="fixed"` | v2：固定 ALiBi 斜率（0 参数） | 34,185,792 | 6.9196 | +0.0236 |
| + `gate=0.1` | v2：每头输出门 | 34,185,856 | 7.0842 | +0.1882 |
| + `key_ctx`（r=8, γ=0.05） | v2：低秩上下文键 | 34,251,392 | 7.1481 | +0.2521 |
| + `vo_rank=16` | v3：低秩 V/O 旁路 | 34,447,936 | 7.2438 | +0.3478 |
| + `relpos`（max 256, init alibi） | v3：可学相对位置查表 | 34,202,176 | 6.8877 | **−0.0083** |
| + `relpos` + `gate=0.1` | v3：位置 + 门控 | 34,202,240 | 6.7748 | **−0.1212** |
| **全栈** `relpos + gate + key_ctx + vo` | v3：最终 CARA | 34,529,984 | **6.6362** | **−0.2598** |

**读法**：原始 CARA（v1）比 MHA 差 +0.42 nats；**位置先验（ALiBi / 可学相对位置表）是最大的单项修复**（最高 −0.42）；在此之上叠门控、上下文键、低秩旁路逐级改善到 6.6362。`relpos` 单独已到 MHA 持平（−0.008），全栈再拉开到 −0.260。

<p align="center">
  <img src="docs/images/ablation_ladder.png" alt="软码消融阶梯" width="88%">
</p>

<p align="center"><sub>软码消融阶梯（identity/identity，base 模型，seed 2024）：灰 = v1 键类型；蓝 = 在 v1 param 上单项加装；青/紫 = 位置先验与组合；绿星 = 全栈。红色虚线为 MHA 6.8960。</sub></p>

### B. 种子复验（全栈，identity/identity）

| seed | CARA 全栈 val | MHA identity 对照 |
|---:|---:|---:|
| 2024 | 6.6362 | 6.8960 |
| 2025 | 6.6521 | 6.9004 |
| 2026 | 6.6225 | （未跑）|
| **均值 ± 标准差** | **6.6369 ± 0.0148** | — |

三个 seed 的 CARA 点值都不高于 MHA 对照；在有同 seed MHA 对照的两个 seed 上优势为 −0.248 ~ −0.260 nats，大于 seed 波动（sd 0.0148）。

### C. 硬码（从头训练）——负结果

`ACT=sign` 表示激活二值化（带 STE），`CODE=sign` 表示码位也二值化（硬码）：

| 模式 | MHA val | CARA 全栈 val | CARA − MHA |
|---|---:|---:|---:|
| `ACT=identity, CODE=identity`（软码） | 6.8960 | 6.6362 | **−0.2598** |
| `ACT=identity, CODE=sign`（只硬码） | 6.8975 | 6.8648 | −0.0327 |
| `ACT=sign, CODE=identity`（只二值激活） | ~7.176（旧基线） | 7.2422 | +0.0661 |
| `ACT=sign, CODE=sign`（完整硬码） | **7.2864** | 7.3546 | **+0.0682** |

**读法**：主要伤害来自二值**激活**（`ACT=sign`）：CARA 7.3124 → 7.2422 是小幅改善但仍落后 MHA；从零训练硬码时 CARA 比 MHA 更差 +0.068，软码期的 −0.26 优势消失。

### D. 软→硬暖启动（warm start）——把差距抹平到「打平」

做法：从已训好的 identity/identity checkpoint 出发（`--init-from`，缺失 0 项 / 多余 0 项），切到目标模式后**续训 5000 步**（优化器与步数重置；其余协议同 A）。两臂并行，x = {CARA 全栈, MHA}。

| 起点 → 目标模式 | 臂 | 起点 val | final val | 相对起点 | 同波 CARA − MHA |
|---|---|---:|---:|---:|---:|
| seed 2024：`identity/identity → ACT=sign, CODE=identity` | MHA warm | 6.8960 | 6.6246 | −0.2714 | — |
| | CARA 全栈 warm | 6.6362 | 6.6336 | −0.0026 | **+0.0090**（略逊）|
| seed 2024：`identity/identity → ACT=sign, CODE=sign` | MHA warm | 6.8960 | 6.6569 | −0.2391 | — |
| | CARA 全栈 warm | 6.6362 | **6.6544** | +0.0182 | **−0.0026**（微幅领先）|
| seed 2025：`identity/identity → ACT=sign, CODE=sign` | MHA warm | 6.9004 | **6.6636** | −0.2368 | — |
| | CARA 全栈 warm | 6.6521 | 6.6774 | +0.0253 | **+0.0138**（落后）|

**两 seed 合计（完整硬码 sign/sign 暖启动）**：CARA 均值 6.6659、MHA 均值 6.6603 → CARA 平均 **+0.0056**（MHA 微优，实质打平）。相对各自从头训硬码（CARA 7.3546、MHA 7.2864），暖启动带来约 −0.63 ~ −0.70 / −0.55 ~ −0.63 的大幅恢复。

<p align="center">
  <img src="docs/images/regime_summary.png" alt="CARA 与 MHA 在各训练范式的验证损失对比" width="92%">
</p>

<p align="center"><sub>CARA 全栈 vs 标准 MHA 在软码、硬码从头训、软→硬暖启动各范式的验证损失（越低越好；Δ = CARA − MHA）。</sub></p>

<p align="center">
  <img src="docs/images/warm_signsign_s2025.png" alt="seed 2025 暖启动 sign/sign 损失曲线" width="92%">
</p>

暖启动后权重探针（CARA）：`native_tau` 均值 ~8.24–8.30；`cara_gate` 全部 64 个为正且从 0.1 增长到均值 ~0.32–0.43（最高 0.77）；`ctx_gamma` 均值 ~0.10–0.11；`cara_relpos` 学出明显的短程近因结构（d=1 列 L1–L7 由 −0.104 升到 +0.26 ~ +0.53）；`vo_Av/Bv/Bo` 范数放大。也就是说，网络在硬码下靠放大门控、加强近因偏置与低秩适配来适应。

**结论（诚实版）**

1. CARA 的价值在于：在**软码**训练下以显著更少的参数取得更低验证损失（−0.26 nats，三 seed 复现），且无需任何全局 `W_K/W_V/W_O`。
2. 其原始 v1 形式（无可学习位置项）很差（+0.42）；**位置先验**是让它有竞争力的关键（可学相对位置表 / ALiBi 斜率）。这是「码寻址检索」要实用化的必要组件。
3. 在**硬码（二值激活）**从零训练下 CARA 不如 MHA（+0.068）；通过**软→硬暖启动**可追到与 MHA 打平（两 seed 均值 MHA 微优 0.006 nats），并保持少 5.95M 参数（−14.7%）。**不要声称 CARA 在硬码下优于 MHA**；优势只在软码 regime 成立。
4. 上述结论基于单个小型底座与预算（5000 步、8 层、d=512）；大规模、长训练下是否成立未验证。`alibi` vs 可学 `relpos` 的单独贡献、更多 seed、更大模型是自然的后续工作。

原始汇总（含逐 500 步曲线、权重探针、每次运行配置）：由 Cabinet_BNN 的 `_cara_merge.py` 生成的 `results/code_parity/attn_cara_summary.json`（在 BNN 仓库中被 gitignore，不随本仓库发布）；本仓库的 `docs/images/` 下保留了对应的损失曲线图。

---

## 在 Cabinet_BNN 中使用

Cabinet_BNN 已同步改为使用本独立包（`cabinet_bnn/bnn/attention.py`）：

```bash
# 1) 先安装本包（可直接装 GitHub 版本，或本地 -e）
pip install "git+https://github.com/Sauomore/CARA-Attention.git"
# 2) 再安装 Cabinet_BNN 的其余依赖
pip install -r requirements.txt
```

`attention.py` 顶部的 `ATTN_CARA_*` / `ATTN_NATIVE_TEMP` 全局开关保留原名称与默认值（供既有 CLI、训练/推理脚本与自检设置），`make_cara_attention(d_model, n_heads, code_table=..., dropout=..., layer_idx=...)` 把它们**显式映射**为 `CaraAttention` 的构造参数：

| Cabinet_BNN 全局量 | 默认 | CaraAttention 参数 |
|---|---:|---|
| `ATTN_NATIVE` | `"none"` | `"CARA"` 时 `CodeTransformerBlock` 用 `CaraAttention` 代替 `CausalSelfAttention` |
| `ATTN_NATIVE_TEMP` | `4.0` | `temp` |
| `ATTN_CARA_KEYS` | `"mix"` | `keys` |
| `ATTN_CARA_ALIBI` / `_M0` / `_RATIO` | `"off"` / 0.30 / 0.65 | `alibi` / `alibi_m0` / `alibi_ratio` |
| `ATTN_CARA_GATE` | `0.0` | `gate` |
| `ATTN_CARA_KEY_CTX` / `_RANK` / `_GAMMA` | False / 8 / 0.05 | `key_ctx` / `key_rank` / `key_gamma` |
| `ATTN_CARA_RELPOS` / `_MAX` / `_INIT` | False / 256 / `"alibi"` | `relpos` / `relpos_max` / `relpos_init` |
| `ATTN_CARA_VO_RANK` | `0` | `vo_rank` |

- 在 BNN 中，`CARA` 模式的注意力子模块**直接就是** `CaraAttention` 实例（`blocks[i].attn`），因此 `state_dict` 键仍为 `blocks.3.attn.wq.weight`、`blocks.3.attn.native_tau`、`blocks.3.attn.cara_relpos`、`blocks.3.attn.ctx_A`…，与抽取前**逐键一致**；旧 checkpoint 用 `load_state_dict(..., strict=True)` 直接加载（缺失 0 项、多余 0 项）。
- 训练/生成脚本不变：`scripts/08_train_lm.py --attn-native CARA --attn-cara-keys param --attn-native-temp 8.0 --attn-cara-gate 0.1 --attn-cara-key-ctx --attn-cara-relpos --attn-cara-vo-rank 16 …`；`12_generate.py`、`31_serve_chat.py`、`43_adapt_compare.py` 从 checkpoint 的 `args` 恢复全局量后自动走新实现。
- 优化器分组特判（`cara_relpos` 进 no_decay）等按参数名进行，键名不变所以照常生效。
- 未安装本包时，BNN 的**非 CARA 模式**仍可导入与运行；一旦以 `ATTN_NATIVE="CARA"` 构造模型会得到一条带安装命令的 `ImportError`。
- 直接在本包外单独构造 `CausalSelfAttention` 并试图用于 CARA 会得到明确的 `RuntimeError`（CARA 不再内联在 BNN 的 `CausalSelfAttention` 中；请用 `CaraAttention` / `make_cara_attention` / `build_transformer`）。

---

## 与 Cabinet_BNN 的边界、兼容性

**从 BNN 抽出了什么**：`CausalSelfAttention` 中 CARA 的构造分支、`_cara_codes`、`_cara_forward`、局部 RNG 常量与 `_cara_local_rng`。抽取后在 BNN 中这些只剩 `make_cara_attention` 与对独立包的导入。

**保持不变（由抽取前/后数值对拍证明）**：

- `state_dict` 键名、键顺序、dtype、形状、每个张量的初值；`named_parameters()` 名称与数量；
- 前向 logits、`blocks.0.attn` 输出、`_cara_codes(ids)` 的 `(hb, pfu)`；
- 7 种配置在固定 seed 下改造前/后**逐位一致**（`torch.equal`）：全栈 `param/gate.1/key_ctx/relpos/vo16`、默认 `mix/4.0/全关`、`static`（`key_ctx=True` 被忽略）、`alibi="learned"`、`alibi="fixed"+relpos(alibi)`、原生 B（`ATTN_NATIVE="B"`）、标准 MHA。BNN 三套 CARA 自检（47 / 81 / 73 项）与其它注意力自检同样全过。
- 旧 ckpt 的 `load_state_dict(strict=True)` 与 `--init-from` 加载结果不变（缺失 0、多余 0）。

**独立包额外补齐的地方**（对 BNN 既有行为无影响）：

- `CaraConfig`、`CaraCodeTable`、`hash_to_spin`、`param_directions` 公共 API；`_cara_codes` 在码表与 `ids` 设备不一致时会自动把码表张量移到 `ids.device`（BNN 原实现要求码表已在同设备；同设备时是零开销 no-op）。
- 独立包对 `code_table=None`、`param_shadow` 列数 ≠ 64、`code_dim ≠ 64`、`d_model % n_heads ≠ 0` 给出明确 `ValueError`；BNN 内 `make_cara_attention` 仍按原逻辑对 `code_table is None` 触发 `AssertionError`。
- 错误信息保留原有关键词（`ATTN_CARA_VO_RANK`、`CARA key_ctx`、`KV cache` 等），BNN 的 v2/v3 自检字符串断言不变。

**两处行为差异须知**：

1. 独立包的**默认构造**是全栈推荐配置；BNN 的全局默认是 legacy v1。跨仓库对照时请显式传参或使用 `CaraConfig.legacy()`。
2. `CausalSelfAttention` 在 BNN 中不再接受 `ATTN_NATIVE == "CARA"` 的直接构造（会抛 `RuntimeError` 指引迁移）；正常经 `build_transformer()` / `CodeTransformerBlock` 的路径完全不受影响，且 `make_cara_attention` 用于原来直接构造单层注意力模块的自检。

---

## 已知限制

- **无 KV cache**：CARA 前向总是全序列重算；`kv_cache is not None` 抛 `RuntimeError("ATTN_NATIVE(CARA) 暂不支持 KV cache")`。自回归生成每步重算全前缀（慢但结果一致）。
- **需要 `token_ids`**：`token_ids=None` 触发 `AssertionError("ATTN_NATIVE(CARA) 需要 token_ids")`。`key_ctx=True` 且非 `static` 时 `token_ids.shape[1]` 必须严格等于查询位置数 `L`（否则 `ValueError` 含 `CARA key_ctx` 与两长度）；关闭 `key_ctx`（或 `static` 自动忽略）时宽于 `L` 的 `ids` 取最后 `L` 列（兼容旧行为）。
- **码空间固定 64 维**：`param_shadow` 列数必须为 64，查询、`ctx_B`、hash 码均按 64 维；不支持其它宽度。
- **hash 码默认随机**：仓库没有内嵌 HSH-64 或语义码表。hash 头要发挥检索语义需外部注入语义码（如 HSH-64 投影码）；随机 hash 头在实验里是稀释项（7.3843 vs param 7.3124）。`CaraCodeTable` 的 `hash_code` 是完整的 64 位随机整数（BNN 的 `WeightCodeTable` 自行初始化/注入，与独立包码表相互独立）。
- **码表不被注意力模块托管**：`CaraAttention` 用 `object.__setattr__` 存引用、不注册子模块，避免 `state_dict` 出现重复键。调用方需自行把码表放在正确设备并（若需要）把它纳入优化器；`CaraAttention.to()` 不会移动它。
- **无 Triton / FlashAttention 融合内核**：`L×L` 打分与稠密 `attn @ v`，纯 PyTorch。`alibi`/`relpos` 在掩码前加到完整 `L×L` 矩阵，相较于更省算的专用内核仅此一处开销；小模型 CPU/单卡实验下可接受。
- **`keys="static"` + `key_ctx=True`**：`key_ctx` 被忽略（不建 `ctx_*`）；BNN 会在模型构造时打印提示，独立包不打印。
- **`dropout`**：标准 `nn.Dropout` 作用在 softmax 权重上；要替换（如测试捕获）可直接赋值 `attn.dropout`。
- **验证范围**：测试与 parity 覆盖 fp32 CPU；CUDA/fp16/bf16 路径在 BNN 训练中实际跑过（CARA 全栈 3 seed + 暖启动等），但本仓库自检未在 GPU 上逐项运行。`torch.compile`、梯度检查点、序列并行未测试。
- **实验范围**：所有经验结论来自单一小型底座（见上）；不要把本仓库的示例结果当作大规模 LLM 的精度承诺。

---

## 仓库结构、自检

```
CARA-Attention/
├── cara_attention/
│   ├── __init__.py        # 公共导出：CaraAttention, CaraConfig, CaraCodeTable, hash_to_spin, param_directions, …
│   ├── attention.py       # CaraAttention：参数、初始化、_cara_codes、_cara_forward、forward
│   ├── codes.py           # CaraCodeTable、hash_to_spin、param_directions、CODE_DIM
│   └── config.py          # CaraConfig（recommended / legacy / build）
├── tests/
│   ├── run_tests.py       # 内置运行器（不依赖 pytest）；pytest 也可直接发现 tests/test_*.py
│   ├── test_codes.py      # 位↔spin、Hamming、64 位边界、码表
│   ├── test_attention.py  # 结构、初始化、局部 RNG、前向/手算、因果性、各开关、梯度、报错
│   └── test_lm_e2e.py     # 微型语言模型端到端过拟合（损失下降）
├── examples/
│   └── toy_lm.py          # 独立小语言模型训练 demo（CPU；可选画损失曲线）
├── docs/
│   ├── RESULTS.md         # 详细结果、图表、复现说明（Cabinet_BNN 实验）
│   └── images/            # 架构图、消融阶梯、范式对比、损失曲线（warm_start_seed2024 / warm_signsign_s2025 / ...）、toy 曲线；图内标注均为英文
├── paper/
│   ├── CARA_Technical_Report.pdf      # 英文版技术报告（14 页，无作者署名；默认英文名）
│   ├── CARA_Technical_Report.zh.pdf   # 中文版技术报告（15 页，无作者署名）
│   ├── REFERENCES.md                  # 参考文献核验清单（英文版，默认）
│   ├── REFERENCES.zh.md               # 参考文献核验清单（中文版）
│   ├── reference_verification.json    # 机器可读核验记录（英文版，默认）
│   └── reference_verification.zh.json # 机器可读核验记录（中文版）
├── LICENSE                # MIT
├── README.md / README.zh.md
└── pyproject.toml
```

运行自检（无需 pytest，约数十秒）：

```bash
python tests/run_tests.py            # 等价：python -X utf8 tests/run_tests.py
# 或（如已安装 pytest）
pytest -q tests
```

`tests/` 覆盖：码位约定 `s=2b−1` 与 Hamming 恒等式（含第 64 位/符号位）、整型位提取往返、`CaraCodeTable` 可复现性；所有开关的参数名/形状/初值/局部 RNG 不耗全局 RNG、未启用模块不注册属性、默认配置 = 全栈、legacy 配置 = v1；前向形状、因果性、手算注意力逐头等价（`mix/param/hash/static`）、`relpos` 初值 == `alibi="fixed"`、`gate`/`ctx`/`vo` 零初值/叠加语义、`_cara_codes`、`token_ids` 长度校验、严格加载与 BNN 键前缀、所有 `ValueError`/`RuntimeError` 分支、全栈反向梯度（含码表 `param_shadow`）、以及一个微型 CARA 语言模型的端到端训练。

---

## 引用与许可

- 许可：[MIT](LICENSE) © 2026 Sauomore。
- 这是研究原型代码；如果使用，请引用本仓库：

```bibtex
@software{cara_attention_2026,
  author  = {Sauomore},
  title   = {CARA-Attention: Code-Addressed Retrieval Attention},
  year    = {2026},
  url     = {https://github.com/Sauomore/CARA-Attention},
  license = {MIT}
}
```

- 实验与训练管线在 [Cabinet_BNN](https://github.com/Sauomore/Cabinet_BNN)；两者通过本仓库的 `CaraAttention` 对接。欢迎在 Issues 报告问题或提出改进。

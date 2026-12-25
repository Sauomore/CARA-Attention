# 参考文献核验清单（CARA 技术报告 · 修订版 2）

**Reference Verification Checklist — CARA Technical Report, Revision 2**

- **核验日期 / Verification date:** 2026-12-25
- **对象 / Scope:** 本报告最终参考文献中的全部 22 条（中英两版 PDF 共用同一份参考文献；正文中每一条都被引用）。
- **机器可读记录 / Machine-readable record:** [`reference_verification.zh.json`](reference_verification.zh.json)
- **结论 / Bottom line:** 最终 22 条均对照一手来源核验（官方会议/期刊页、Crossref、arXiv、GitHub）；0 条“列而未引”，0 条“引而未列”。相对已撤回的首版英文报告：删除 1 条从未引用的条目（RMSNorm）；更正 RoFormer 版本/作者顺序、Charikar DOI 与页码、两条软件引用题名；6 条会场无法从一手来源确认的条目（4、5、14、15、21、22）按已核实的 arXiv 预印本引用，不声称会议；正式条目只保留一手来源可核实的字段（1、6 不再写仅见于索引的页码）。

## 1. 相对已撤回首版英文报告的更正 / What changed

| # | 条目 | 旧版问题 | 本次更正 |
|---|---|---|---|
| 13 | RoFormer | 旧版把期刊版作者顺序（J. Su, M. Ahmed, Y. Lu, S. Pan, W. Bo, Y. Liu）与 “arXiv:2104.09864, 2021” 混用，且 “W. Bo” 姓名顺序有误 | 统一引用期刊版：J. Su, M. Ahmed, Y. Lu, S. Pan, B. Wen, Y. Liu；*Neurocomputing* **568**:127063, 2024；DOI 10.1016/j.neucom.2023.127063；键名改为 `su2024roformer` |
| 10 | Charikar 2002 | 旧版未给 DOI 与页码；核验时特意核对了容易误配的相邻 DOI | 正确 DOI **10.1145/509907.509965**，页码 **380–388**（STOC 2002）。DOI 10.1145/509907.509980 属于 Canetti 等人的另一篇 STOC 2002 论文（pp. 494–503），**不是** Charikar，已排除 |
| — | `zhang2019rmsnorm`（RMSNorm） | 列在旧版参考文献中，但正文从未引用（0 次），正文也不讨论 RMSNorm | **删除** |
| 8 | Cabinet_hsh64 | 旧版题名 “HSH-64: a 64-bit Hamming-space semantic codec” 是自拟的（包括自拟的全称展开），不是仓库名或官方题名 | 改为仓库实际名称 `Cabinet_hsh64 [computer software]`；仓库描述原文见逐条记录 |
| 7 | Cabinet_BNN | 旧版副标题 “a research testbed for language models with code-generated per-token weights” 是编辑转述，不是官方题名 | 改为仓库实际名称 `Cabinet_BNN [computer software]`；仓库描述原文见逐条记录 |
| 18 | Binarized Neural Networks | 旧版的 NeurIPS 版题名/作者顺序需要确认，且 arXiv 版题名与作者顺序不同 | 确认以 **NeurIPS 2016 官方页**为准：题名 “Binarized Neural Networks”，作者顺序 Hubara, Courbariaux, Soudry, El-Yaniv, Bengio；不附与之不同的 arXiv 记录 |
| 4、5、14、15 | Performers；Reformer；ALiBi；LoRA | 旧版分别标为 ICLR 2021 / 2020 / 2022 / 2022；核验当日 OpenReview 官方页被拦截，OpenAlex 索引记录不足以作一手确认 | 改按已核实的 **arXiv 预印本**引用：`arXiv:2009.14794` (2020)、`arXiv:2001.04451` (2020)、`arXiv:2108.12409` (2021)、`arXiv:2106.09685` (2021)，不声称会议 |
| 21、22 | AdamW；Mixed Precision Training | 旧版称 ICLR 2019 / ICLR 2018；可访问来源只确认了 arXiv 元数据 | 按已核实的 **arXiv 预印本**引用：**arXiv:1711.05101v3 (2019)** 与 **arXiv:1710.03740v3 (2018)**，不声称会议 |
| 其余 | 1–3、6、9、11–13、16–20 | 多数缺少 arXiv 编号 / DOI / 页码 / 卷号（部分旧条目已有 arXiv 编号） | 在已核实范围内补全；正式条目只写一手来源可核实的字段（例如 1、6 不再写仅见于 OpenAlex 索引的页码），详见逐条记录 |

> 关于 Charikar 的 DOI：核验时直接查询了 `10.1145/509907.509980`，Crossref 返回的是 Ran Canetti, Yehuda Lindell, Rafail Ostrovsky, Amit Sahai 的 *Universally composable two-party and multi-party secure computation*（STOC 2002, pp. 494–503）。它和 Charikar 的论文同属 STOC 2002，DOI 只差几位，是最容易误配的一处，本报告最终仅使用 `10.1145/509907.509965`。

## 2. 核验来源与方法 / Method

每条参考文献至少对照以下一类来源；一手来源优先：

- **NeurIPS 官方论文集**（papers.nips.cc）：逐条检索 2015 / 2016 / 2017 / 2019 年索引页与论文摘要页，核对题名、作者、卷号。
- **PMLR**（proceedings.mlr.press）：ICML 2020（v119）与 ICML 2019（v97）官方论文页，核对作者、会议届次、卷号与页码。
- **JMLR**（jmlr.org）：T5 论文官方页，核对 21(140):1−67。
- **ACL Anthology**（aclanthology.org）：N18-2074 官方页，并用 Crossref 核对 DOI 与页码。
- **Crossref REST API**：按 DOI 精确查询（STOC、ACL、ECCV、Neurocomputing），以及按题名/作者检索（Charikar）。
- **arXiv API**（export.arxiv.org/api/query）：17 条 arXiv 记录的题名、作者顺序、首次提交/更新日期与版本号。
- **OpenAlex API**：仅作索引交叉核对（如卷号、是否只有预印本记录）；正式条目字段以一手来源为准，不把 OpenAlex 作为会场或页码的依据。
- **GitHub REST API**：两个软件仓库的公开性、所有者、许可证、描述与创建日期。

**访问限制（如实说明）**：DBLP 返回反爬页（Anubis），Semantic Scholar 返回 HTTP 429；OpenReview 的 API 返回 403、网页触发人机校验，因此未能直接读取 OpenReview 官方页。对于条目 4（Performers）、5（Reformer）、14（ALiBi）、15（LoRA），因无法从一手来源确认会场，正式条目改按 arXiv 预印本引用（年份取 arXiv 首次提交年 2020 / 2020 / 2021 / 2021）；条目 21、22 同样按 arXiv 版本引用。这六条均不声称会议会场。另：条目 1、6 的页码仅见于 OpenAlex 索引，NeurIPS 官方摘要页未列页码，因此正式条目不再写页码。

## 3. 逐条核验记录 / Entry-by-entry record

### [1] `vaswani2017attention` — Attention Is All You Need

- **条目（与本报告参考文献一致）**：A. Vaswani, N. Shazeer, N. Parmar, J. Uszkoreit, L. Jones, A. N. Gomez, L. Kaiser, and I. Polosukhin. Attention is all you need. In Advances in Neural Information Processing Systems (NeurIPS), volume 30, 2017. arXiv:1706.03762.
- **类型 / 年份**：conference / 2017；卷/文章号：30
- **arXiv**：`1706.03762`（https://arxiv.org/abs/1706.03762）
- **核验来源**：
  - NeurIPS 官方论文页 (NIPS 2017)：<https://papers.nips.cc/paper_files/paper/2017/hash/3f5ee243547dee91fbd053c1c4a845aa-Abstract.html>
  - NeurIPS 官方索引页 (2017)：<https://papers.nips.cc/paper_files/paper/2017>
  - arXiv 记录：<https://arxiv.org/abs/1706.03762>
  - OpenAlex 记录（卷 30、页 5998-6008）：<https://api.openalex.org/works?search=Attention+is+all+you+need>
- **核验结论**：NeurIPS 官方页题名为 “Attention is all you Need”，作者 8 人，Advances in Neural Information Processing Systems 30 (NIPS 2017)；arXiv:1706.03762 记录 8 位作者（拼写 Niki Parmar、Lukasz Kaiser）。OpenAlex 索引另列页码 5998-6008，但 NeurIPS 官方摘要页未列页码，正式条目因此不写页码（只用一手来源可核实的字段）。
- **相对已撤回首版的改动**：补全卷 30 与 arXiv 编号；作者与题名不变（条目标题按句首大写排版）。

### [2] `shazeer2019fast` — Fast Transformer Decoding: One Write-Head is All You Need

- **条目（与本报告参考文献一致）**：N. Shazeer. Fast transformer decoding: One write-head is all you need. arXiv preprint arXiv:1911.02150, 2019.
- **类型 / 年份**：preprint / 2019
- **arXiv**：`1911.02150`（https://arxiv.org/abs/1911.02150）
- **核验来源**：
  - arXiv 记录：<https://arxiv.org/abs/1911.02150>
  - OpenAlex 记录（仅 arXiv 预印本）：<https://api.openalex.org/works?search=Fast+Transformer+Decoding+One+Write-Head+is+All+You+Need>
- **核验结论**：arXiv:1911.02150v1，唯一作者 Noam Shazeer，提交日期 2019-11-06。OpenAlex 记录类型为 preprint、来源 arXiv；不见会议/期刊发表记录，故按预印本引用。
- **相对已撤回首版的改动**：补全 arXiv 编号；作者、题名、年份不变。

### [3] `katharopoulos2020transformers` — Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention

- **条目（与本报告参考文献一致）**：A. Katharopoulos, A. Vyas, N. Pappas, and F. Fleuret. Transformers are RNNs: Fast autoregressive transformers with linear attention. In Proceedings of the 37th International Conference on Machine Learning (ICML), PMLR 119:5156-5165, 2020. arXiv:2006.16236.
- **类型 / 年份**：conference / 2020；卷/文章号：119；页码/文章号：5156-5165
- **arXiv**：`2006.16236`（https://arxiv.org/abs/2006.16236）
- **核验来源**：
  - PMLR 官方论文页 (v119)：<https://proceedings.mlr.press/v119/katharopoulos20a.html>
  - arXiv 记录：<https://arxiv.org/abs/2006.16236>
- **核验结论**：PMLR 官方页：Proceedings of the 37th International Conference on Machine Learning, PMLR 119:5156-5165, 2020；作者 4 人与 arXiv 记录一致。
- **相对已撤回首版的改动**：补全 PMLR 卷 119 与页码 5156-5165、arXiv 编号。

### [4] `choromanski2021rethinking` — Rethinking Attention with Performers

- **条目（与本报告参考文献一致）**：K. Choromanski, V. Likhosherstov, D. Dohan, X. Song, A. Gane, T. Sarlos, P. Hawkins, J. Davis, A. Mohiuddin, L. Kaiser, D. Belanger, L. Colwell, and A. Weller. Rethinking attention with Performers. arXiv preprint arXiv:2009.14794, 2020.
- **类型 / 年份**：preprint / 2020
- **arXiv**：`2009.14794`（https://arxiv.org/abs/2009.14794）
- **核验来源**：
  - arXiv 记录：<https://arxiv.org/abs/2009.14794>
  - OpenAlex 索引记录（仅作交叉核对，不用于正式条目）：<https://api.openalex.org/works?search=Rethinking+Attention+with+Performers>
- **核验结论**：arXiv:2009.14794v4（2020-09-30 首次提交，2022-11-19 更新），13 位作者。OpenAlex 索引列为 ICLR 2021，但 OpenReview 官方页在核验时被反爬/人机校验拦截，未能从一手来源确认会场，因此正式条目按已核实的 arXiv 预印本（2020）引用，不写会议。
- **相对已撤回首版的改动**：旧版写 “In International Conference on Learning Representations (ICLR), 2021. arXiv:2009.14794.”。因会场未能从可访问的一手来源确认，改按 arXiv:2009.14794, 2020 引用，不声称会议；作者与题名按 arXiv 记录核对。

### [5] `kitaev2020reformer` — Reformer: The Efficient Transformer

- **条目（与本报告参考文献一致）**：N. Kitaev, Ł. Kaiser, and A. Levskaya. Reformer: The efficient transformer. arXiv preprint arXiv:2001.04451, 2020.
- **类型 / 年份**：preprint / 2020
- **arXiv**：`2001.04451`（https://arxiv.org/abs/2001.04451）
- **核验来源**：
  - arXiv 记录：<https://arxiv.org/abs/2001.04451>
  - OpenAlex 索引记录（仅作交叉核对，不用于正式条目）：<https://api.openalex.org/works?search=Reformer+The+Efficient+Transformer>
- **核验结论**：arXiv:2001.04451v2（2020-01-13 首次提交），3 位作者。OpenAlex 索引列为 ICLR 2020，但未能直接读取 OpenReview 官方页，因此正式条目按已核实的 arXiv 预印本引用，不写会议。
- **相对已撤回首版的改动**：旧版写 “In International Conference on Learning Representations (ICLR), 2020. arXiv:2001.04451.”。因会场未能从可访问的一手来源确认，改按 arXiv:2001.04451, 2020 引用，不声称会议。

### [6] `lample2019large` — Large Memory Layers with Product Keys

- **条目（与本报告参考文献一致）**：G. Lample, A. Sablayrolles, M. Ranzato, L. Denoyer, and H. Jégou. Large memory layers with product keys. In Advances in Neural Information Processing Systems (NeurIPS), volume 32, 2019. arXiv:1907.05242.
- **类型 / 年份**：conference / 2019；卷/文章号：32
- **arXiv**：`1907.05242`（https://arxiv.org/abs/1907.05242）
- **核验来源**：
  - NeurIPS 官方论文页 (NeurIPS 2019)：<https://papers.nips.cc/paper_files/paper/2019/hash/9d8df73a3cfbf3c5b47bc9b50f214aff-Abstract.html>
  - NeurIPS 官方索引页 (2019)：<https://papers.nips.cc/paper_files/paper/2019>
  - arXiv 记录：<https://arxiv.org/abs/1907.05242>
  - OpenAlex 索引记录（仅作交叉核对，不用于正式条目）：<https://api.openalex.org/works?search=Large+Memory+Layers+with+Product+Keys>
- **核验结论**：NeurIPS 官方页题名 “Large Memory Layers with Product Keys”，作者顺序 Guillaume Lample, Alexandre Sablayrolles, Marc’Aurelio Ranzato, Ludovic Denoyer, Herve Jegou（官方页未带重音符号），Advances in Neural Information Processing Systems 32 (NeurIPS 2019)。OpenAlex 索引另列页码 8548-8559，但 NeurIPS 官方摘要页未列页码，正式条目不写页码。
- **相对已撤回首版的改动**：补全卷 32 与 arXiv 编号；作者不变；不写仅见于索引的页码。

### [7] `cabinetbnn` — Cabinet_BNN [computer software]

- **条目（与本报告参考文献一致）**：Sauomore. Cabinet_BNN [computer software]. GitHub, 2026. https://github.com/Sauomore/Cabinet_BNN.
- **类型 / 年份**：software / 2026
- **URL**：https://github.com/Sauomore/Cabinet_BNN
- **核验来源**：
  - GitHub 仓库：<https://github.com/Sauomore/Cabinet_BNN>
  - GitHub REST API 元数据：<https://api.github.com/repos/Sauomore/Cabinet_BNN>
- **核验结论**：公开仓库（API private=false，MIT，创建于 2026-09-26）。仓库描述原文：“Research: can a token's weights be generated from a 64-bit code rather than looked up from a global tensor? Binary activations, shared low-rank basis, 41.6M-param LM.”
- **相对已撤回首版的改动**：旧版题名 “Cabinet_BNN: a research testbed for language models with code-generated per-token weights” 是编辑自拟的转述，不是仓库官方题名。现改为仓库名 Cabinet_BNN + [computer software]，不再使用自拟副标题。

### [8] `cabinethsh64` — Cabinet_hsh64 [computer software]

- **条目（与本报告参考文献一致）**：Sauomore. Cabinet_hsh64 [computer software]. GitHub, 2026. https://github.com/Sauomore/Cabinet_hsh64.
- **类型 / 年份**：software / 2026
- **URL**：https://github.com/Sauomore/Cabinet_hsh64
- **核验来源**：
  - GitHub 仓库：<https://github.com/Sauomore/Cabinet_hsh64>
  - GitHub REST API 元数据：<https://api.github.com/repos/Sauomore/Cabinet_hsh64>
- **核验结论**：公开仓库（API private=false，MIT，创建于 2026-07-21）。仓库描述原文：“Give every word a 64-bit semantic fingerprint — one u64, one POPCNT, pure CPU. Recall@10 0.74; scale-stable from 3k to 16k words.” homepage 字段为 https://doi.org/10.5281/zenodo.21721838（该 Zenodo 记录本身未单独下载核验，故不写入参考文献条目）。正文以 HSH-64 指代该仓库实现的哈希编解码器。
- **相对已撤回首版的改动**：旧版题名 “HSH-64: a 64-bit Hamming-space semantic codec” 是自拟题名（含自拟全称展开），不是仓库名或官方题名。现改为仓库实际名称 Cabinet_hsh64 + [computer software]。

### [9] `indyk1998approximate` — Approximate nearest neighbors: towards removing the curse of dimensionality

- **条目（与本报告参考文献一致）**：P. Indyk and R. Motwani. Approximate nearest neighbors: Towards removing the curse of dimensionality. In Proceedings of the 30th Annual ACM Symposium on Theory of Computing (STOC), pages 604-613, 1998. DOI: 10.1145/276698.276876.
- **类型 / 年份**：conference / 1998；页码/文章号：604-613
- **DOI**：`10.1145/276698.276876`（https://doi.org/10.1145/276698.276876）
- **核验来源**：
  - Crossref 记录：<https://api.crossref.org/works/10.1145/276698.276876>
  - OpenAlex 记录：<https://api.openalex.org/works?search=Approximate+Nearest+Neighbors+Towards+Removing+the+Curse+of+Dimensionality>
- **核验结论**：Crossref（DOI 10.1145/276698.276876）：Piotr Indyk, Rajeev Motwani，Proceedings of the thirtieth annual ACM symposium on Theory of computing – STOC '98，1998，pages 604-613。Crossref 题名字段截断为 “Approximate nearest neighbors”；带副标题的完整题名见 OpenAlex 及 ACM 记录。
- **相对已撤回首版的改动**：补全页码 604-613 与 DOI；作者、题名、会议、年份不变。

### [10] `charikar2002similarity` — Similarity estimation techniques from rounding algorithms

- **条目（与本报告参考文献一致）**：M. S. Charikar. Similarity estimation techniques from rounding algorithms. In Proceedings of the 34th Annual ACM Symposium on Theory of Computing (STOC), pages 380-388, 2002. DOI: 10.1145/509907.509965.
- **类型 / 年份**：conference / 2002；页码/文章号：380-388
- **DOI**：`10.1145/509907.509965`（https://doi.org/10.1145/509907.509965）
- **核验来源**：
  - Crossref 记录：<https://api.crossref.org/works/10.1145/509907.509965>
  - Crossref 检索（query.bibliographic）：<https://api.crossref.org/works?query.bibliographic=Similarity+estimation+techniques+from+rounding+algorithms+Charikar>
  - OpenAlex 记录：<https://api.openalex.org/works?search=Similarity+estimation+techniques+from+rounding+algorithms>
- **核验结论**：Crossref：Moses S. Charikar，Proceedings of the thirty-fourth annual ACM symposium on Theory of computing，2002，pages 380-388，DOI 10.1145/509907.509965。特别核对：DOI 10.1145/509907.509980 对应的是 Ran Canetti, Yehuda Lindell, Rafail Ostrovsky, Amit Sahai 的 “Universally composable two-party and multi-party secure computation”（STOC 2002, pp. 494-503），与本条目无关，严禁作为 Charikar 的 DOI。
- **相对已撤回首版的改动**：补全正确 DOI 10.1145/509907.509965 与页码 380-388；核验中专门排除了容易被误配的相邻 DOI 10.1145/509907.509980。

### [11] `shaw2018self` — Self-Attention with Relative Position Representations

- **条目（与本报告参考文献一致）**：P. Shaw, J. Uszkoreit, and A. Vaswani. Self-attention with relative position representations. In Proceedings of the 2018 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies (NAACL-HLT), volume 2 (Short Papers), pages 464-468, 2018. DOI: 10.18653/v1/N18-2074.
- **类型 / 年份**：conference / 2018；卷/文章号：2；页码/文章号：464-468
- **DOI**：`10.18653/v1/N18-2074`（https://doi.org/10.18653/v1/N18-2074）
- **核验来源**：
  - ACL Anthology 官方页 (N18-2074)：<https://aclanthology.org/N18-2074/>
  - Crossref 记录：<https://api.crossref.org/works/10.18653/v1/N18-2074>
  - OpenAlex 记录：<https://api.openalex.org/works?search=Self-Attention+with+Relative+Position+Representations>
- **核验结论**：ACL Anthology 页：Peter Shaw, Jakob Uszkoreit, Ashish Vaswani；NAACL-HLT 2018, Volume 2 (Short Papers)。Crossref：pages 464-468，DOI 10.18653/v1/n18-2074（出版方记录为小写；canonical 形式 10.18653/v1/N18-2074）。
- **相对已撤回首版的改动**：补全 DOI、卷次（Volume 2, Short Papers）与页码 464-468。

### [12] `raffel2020t5` — Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer

- **条目（与本报告参考文献一致）**：C. Raffel, N. Shazeer, A. Roberts, K. Lee, S. Narang, M. Matena, Y. Zhou, W. Li, and P. J. Liu. Exploring the limits of transfer learning with a unified text-to-text transformer. Journal of Machine Learning Research, 21(140):1-67, 2020.
- **类型 / 年份**：journal / 2020；卷/文章号：21；页码/文章号：1-67 (article 140)
- **arXiv**：`1910.10683`（https://arxiv.org/abs/1910.10683）
- **核验来源**：
  - JMLR 官方论文页：<https://jmlr.org/papers/v21/20-074.html>
  - arXiv 记录：<https://arxiv.org/abs/1910.10683>
  - OpenAlex 记录：<https://api.openalex.org/works?search=Exploring+the+Limits+of+Transfer+Learning+with+a+Unified+Text-to-Text+Transformer>
- **核验结论**：JMLR 官方页：Colin Raffel, Noam Shazeer, Adam Roberts, Katherine Lee, Sharan Narang, Michael Matena, Yanqi Zhou, Wei Li, Peter J. Liu；21(140):1−67, 2020。OpenAlex 记录 volume 21, issue 140, first_page 1, last_page 67。arXiv:1910.10683。
- **相对已撤回首版的改动**：补全 arXiv 编号；作者、卷期页与旧版一致。

### [13] `su2024roformer` — RoFormer: Enhanced Transformer with Rotary Position Embedding

- **条目（与本报告参考文献一致）**：J. Su, M. Ahmed, Y. Lu, S. Pan, B. Wen, and Y. Liu. RoFormer: Enhanced transformer with rotary position embedding. Neurocomputing, 568:127063, 2024. DOI: 10.1016/j.neucom.2023.127063. arXiv:2104.09864.
- **类型 / 年份**：journal / 2024；卷/文章号：568；页码/文章号：127063 (article number)
- **DOI**：`10.1016/j.neucom.2023.127063`（https://doi.org/10.1016/j.neucom.2023.127063）
- **arXiv**：`2104.09864`（https://arxiv.org/abs/2104.09864）
- **核验来源**：
  - Crossref 记录（期刊版）：<https://api.crossref.org/works/10.1016/j.neucom.2023.127063>
  - OpenAlex 记录（期刊版）：<https://api.openalex.org/works?search=RoFormer+Enhanced+Transformer+with+Rotary+Position+Embedding>
  - arXiv 记录（预印本版）：<https://arxiv.org/abs/2104.09864>
- **核验结论**：期刊版（Crossref DOI 10.1016/j.neucom.2023.127063）：Neurocomputing, volume 568, page/article-number 127063，published-print 2024-02；作者 Jianlin Su, Murtadha Ahmed, Yu Lu, Shengfeng Pan, Wen Bo（Crossref 字段顺序；姓名顺序按 OpenAlex/arXiv 为 Bo Wen）, Yunfeng Liu。arXiv:2104.09864v5（2023-11-08）作者顺序不同：Jianlin Su, Yu Lu, Shengfeng Pan, Ahmed Murtadha, Bo Wen, Yunfeng Liu。本次引用期刊版，按期刊版作者顺序；OpenAlex 把该期刊记录标为 2023（可能为在线优先年），以 Crossref 的 2024-02 为准。
- **相对已撤回首版的改动**：旧版把期刊版作者顺序（J. Su, M. Ahmed, ...）与 “arXiv preprint arXiv:2104.09864, 2021” 混用，且把 Bo Wen 写成 “W. Bo”（姓名顺序错误）。现统一改为引用期刊版：作者 J. Su, M. Ahmed, Y. Lu, S. Pan, B. Wen, Y. Liu；Neurocomputing 568:127063, 2024；补 DOI 与 arXiv 编号；引用键由 su2021roformer 改为 su2024roformer。

### [14] `press2022train` — Train Short, Test Long: Attention with Linear Biases Enables Input Length Extrapolation

- **条目（与本报告参考文献一致）**：O. Press, N. A. Smith, and M. Lewis. Train short, test long: Attention with linear biases enables input length extrapolation. arXiv preprint arXiv:2108.12409, 2021.
- **类型 / 年份**：preprint / 2021
- **arXiv**：`2108.12409`（https://arxiv.org/abs/2108.12409）
- **核验来源**：
  - arXiv 记录：<https://arxiv.org/abs/2108.12409>
  - OpenAlex 索引记录（仅作交叉核对，不用于正式条目）：<https://api.openalex.org/works?search=Train+Short+Test+Long+Attention+with+Linear+Biases>
- **核验结论**：arXiv:2108.12409v2（2021-08-27 首次提交，2022-04-22 更新），3 位作者。OpenAlex 索引列为 ICLR 2022，但未能直接读取 OpenReview 官方页，因此正式条目按已核实的 arXiv 预印本（2021）引用，不写会议。
- **相对已撤回首版的改动**：旧版写 “In International Conference on Learning Representations (ICLR), 2022. arXiv:2108.12409.”。因会场未能从可访问的一手来源确认，改按 arXiv:2108.12409, 2021 引用，不声称会议。

### [15] `hu2022lora` — LoRA: Low-Rank Adaptation of Large Language Models

- **条目（与本报告参考文献一致）**：E. J. Hu, Y. Shen, P. Wallis, Z. Allen-Zhu, Y. Li, S. Wang, L. Wang, and W. Chen. LoRA: Low-rank adaptation of large language models. arXiv preprint arXiv:2106.09685, 2021.
- **类型 / 年份**：preprint / 2021
- **arXiv**：`2106.09685`（https://arxiv.org/abs/2106.09685）
- **核验来源**：
  - arXiv 记录：<https://arxiv.org/abs/2106.09685>
  - OpenAlex 索引记录（仅作交叉核对，不用于正式条目）：<https://api.openalex.org/works?search=LoRA+Low-Rank+Adaptation+of+Large+Language+Models>
- **核验结论**：arXiv:2106.09685v2（2021-06-17 首次提交，2021-10-16 更新），8 位作者。OpenAlex 索引列为 ICLR 2022，但未能直接读取 OpenReview 官方页，因此正式条目按已核实的 arXiv 预印本（2021）引用，不写会议。
- **相对已撤回首版的改动**：旧版写 “In International Conference on Learning Representations (ICLR), 2022. arXiv:2106.09685.”。因会场未能从可访问的一手来源确认，改按 arXiv:2106.09685, 2021 引用，不声称会议。

### [16] `houlsby2019parameter` — Parameter-Efficient Transfer Learning for NLP

- **条目（与本报告参考文献一致）**：N. Houlsby, A. Giurgiu, S. Jastrzebski, B. Morrone, Q. De Laroussilhe, A. Gesmundo, M. Attariyan, and S. Gelly. Parameter-efficient transfer learning for NLP. In Proceedings of the 36th International Conference on Machine Learning (ICML), PMLR 97:2790-2799, 2019. arXiv:1902.00751.
- **类型 / 年份**：conference / 2019；卷/文章号：97；页码/文章号：2790-2799
- **arXiv**：`1902.00751`（https://arxiv.org/abs/1902.00751）
- **核验来源**：
  - PMLR 官方论文页 (v97)：<https://proceedings.mlr.press/v97/houlsby19a.html>
  - arXiv 记录：<https://arxiv.org/abs/1902.00751>
- **核验结论**：PMLR 官方页：Proceedings of the 36th International Conference on Machine Learning, PMLR 97:2790-2799, 2019；作者 8 人，官方页写 “Quentin De Laroussilhe”（arXiv 记录写 “Quentin de Laroussilhe”，仅大小写差异）。
- **相对已撤回首版的改动**：补全 PMLR 卷 97、页码 2790-2799、arXiv 编号；作者 Q. De Laroussilhe 大小写按 PMLR 官方页。

### [17] `courbariaux2015binaryconnect` — BinaryConnect: Training Deep Neural Networks with binary weights during propagations

- **条目（与本报告参考文献一致）**：M. Courbariaux, Y. Bengio, and J.-P. David. BinaryConnect: Training deep neural networks with binary weights during propagations. In Advances in Neural Information Processing Systems (NeurIPS), volume 28, 2015. arXiv:1511.00363.
- **类型 / 年份**：conference / 2015；卷/文章号：28
- **arXiv**：`1511.00363`（https://arxiv.org/abs/1511.00363）
- **核验来源**：
  - NeurIPS 官方论文页 (NIPS 2015)：<https://papers.nips.cc/paper_files/paper/2015/hash/3e15cc11f979ed25912dff5b0669f2cd-Abstract.html>
  - NeurIPS 官方索引页 (2015)：<https://papers.nips.cc/paper_files/paper/2015>
  - arXiv 记录：<https://arxiv.org/abs/1511.00363>
  - OpenAlex 记录：<https://api.openalex.org/works?search=BinaryConnect+Training+Deep+Neural+Networks+with+Binary+Weights>
- **核验结论**：NeurIPS 官方页题名 “BinaryConnect: Training Deep Neural Networks with binary weights during propagations”，作者 Matthieu Courbariaux, Yoshua Bengio, Jean-Pierre David，Advances in Neural Information Processing Systems 28 (NIPS 2015)。arXiv:1511.00363 与官方页题名/作者一致。OpenAlex 另给出页 3105-3113；本报告条目未列页码。
- **相对已撤回首版的改动**：补全卷 28 与 arXiv 编号；题名按官方页大小写。

### [18] `hubara2016bnn` — Binarized Neural Networks

- **条目（与本报告参考文献一致）**：I. Hubara, M. Courbariaux, D. Soudry, R. El-Yaniv, and Y. Bengio. Binarized neural networks. In Advances in Neural Information Processing Systems (NeurIPS), volume 29, 2016.
- **类型 / 年份**：conference / 2016；卷/文章号：29
- **核验来源**：
  - NeurIPS 官方论文页 (NIPS 2016)：<https://papers.nips.cc/paper_files/paper/2016/hash/d8330f857a17c53d217014ee776bfd50-Abstract.html>
  - NeurIPS 官方索引页 (2016)：<https://papers.nips.cc/paper_files/paper/2016>
  - arXiv 预印本（题名/作者顺序不同，仅用于区分，不作为所引版本）：<https://arxiv.org/abs/1602.02830>
- **核验结论**：NeurIPS 官方页题名 “Binarized Neural Networks”，作者顺序 Itay Hubara, Matthieu Courbariaux, Daniel Soudry, Ran El-Yaniv, Yoshua Bengio，Advances in Neural Information Processing Systems 29 (NIPS 2016)。arXiv:1602.02830 题名为 “Binarized Neural Networks: Training Deep Neural Networks with Weights and Activations Constrained to +1 or -1”，作者顺序以 Courbariaux, Hubara 开头，是不同版本；本报告引用 NeurIPS 2016 版，不附 arXiv 编号以免混淆。
- **相对已撤回首版的改动**：核对后确认旧版题名、作者顺序即为 NeurIPS 官方版；补全卷 29。未混入 arXiv 版题名/作者顺序。

### [19] `rastegari2016xnornet` — XNOR-Net: ImageNet Classification Using Binary Convolutional Neural Networks

- **条目（与本报告参考文献一致）**：M. Rastegari, V. Ordonez, J. Redmon, and A. Farhadi. XNOR-Net: ImageNet classification using binary convolutional neural networks. In Computer Vision - ECCV 2016, Lecture Notes in Computer Science, pages 525-542. Springer, 2016. DOI: 10.1007/978-3-319-46493-0_32.
- **类型 / 年份**：conference / 2016；页码/文章号：525-542
- **DOI**：`10.1007/978-3-319-46493-0_32`（https://doi.org/10.1007/978-3-319-46493-0_32）
- **arXiv**：`1603.05279`（https://arxiv.org/abs/1603.05279）
- **核验来源**：
  - Crossref 记录：<https://api.crossref.org/works/10.1007/978-3-319-46493-0_32>
  - OpenAlex 记录：<https://api.openalex.org/works?search=XNOR-Net+ImageNet+Classification+Using+Binary+Convolutional+Neural+Networks>
  - arXiv 记录：<https://arxiv.org/abs/1603.05279>
- **核验结论**：Crossref：Mohammad Rastegari, Vicente Ordonez, Joseph Redmon, Ali Farhadi；Lecture Notes in Computer Science / Computer Vision – ECCV 2016；2016；pages 525-542；DOI 10.1007/978-3-319-46493-0_32；publisher Springer International Publishing。OpenAlex 同样给出 pp. 525-542。arXiv:1603.05279。
- **相对已撤回首版的改动**：补全会议论文集名（ECCV 2016, LNCS, Springer）、页码 525-542、DOI（下划线在 LaTeX 中已转义）与 arXiv 编号。

### [20] `bengio2013estimating` — Estimating or Propagating Gradients Through Stochastic Neurons for Conditional Computation

- **条目（与本报告参考文献一致）**：Y. Bengio, N. Léonard, and A. Courville. Estimating or propagating gradients through stochastic neurons for conditional computation. arXiv preprint arXiv:1308.3432, 2013.
- **类型 / 年份**：preprint / 2013
- **arXiv**：`1308.3432`（https://arxiv.org/abs/1308.3432）
- **核验来源**：
  - arXiv 记录：<https://arxiv.org/abs/1308.3432>
  - OpenAlex 记录：<https://api.openalex.org/works?search=Estimating+or+Propagating+Gradients+Through+Stochastic+Neurons>
- **核验结论**：arXiv:1308.3432v1，2013-08-15 提交；作者 Yoshua Bengio, Nicholas Léonard, Aaron Courville。
- **相对已撤回首版的改动**：核对 arXiv 编号、作者（Nicholas Léonard）与题名；无实质改动。

### [21] `loshchilov2019decoupled` — Decoupled Weight Decay Regularization

- **条目（与本报告参考文献一致）**：I. Loshchilov and F. Hutter. Decoupled weight decay regularization. arXiv preprint arXiv:1711.05101v3, 2019.
- **类型 / 年份**：preprint / 2019
- **arXiv**：`1711.05101`（https://arxiv.org/abs/1711.05101）
- **核验来源**：
  - arXiv 记录：<https://arxiv.org/abs/1711.05101>
  - OpenAlex 记录（该 DOI 对应 arXiv 预印本）：<https://api.openalex.org/works/https://doi.org/10.48550/arxiv.1711.05101>
- **核验结论**：arXiv:1711.05101v3，2019-01-04 更新（v1 提交 2017-11-14）；作者 Ilya Loshchilov, Frank Hutter。OpenAlex 该记录类型 preprint、来源 arXiv。本次核验无法访问 OpenReview 官方页（403/人机校验）、DBLP（反爬），因此不能从可访问来源独立确认 ICLR 2019 会场，按 arXiv v3 引用，不声称会议会场。
- **相对已撤回首版的改动**：旧版写 “In International Conference on Learning Representations (ICLR), 2019.”；因会场未能从可访问来源复核，改为引用 arXiv:1711.05101v3, 2019。

### [22] `micikevicius2018mixed` — Mixed Precision Training

- **条目（与本报告参考文献一致）**：P. Micikevicius, S. Narang, J. Alben, G. Diamos, E. Elsen, D. Garcia, B. Ginsburg, M. Houston, O. Kuchaiev, G. Venkatesh, and H. Wu. Mixed precision training. arXiv preprint arXiv:1710.03740v3, 2018.
- **类型 / 年份**：preprint / 2018
- **arXiv**：`1710.03740`（https://arxiv.org/abs/1710.03740）
- **核验来源**：
  - arXiv 记录：<https://arxiv.org/abs/1710.03740>
  - OpenAlex 记录（该 DOI 对应 arXiv 预印本）：<https://api.openalex.org/works/https://doi.org/10.48550/arxiv.1710.03740>
- **核验结论**：arXiv:1710.03740v3，2018-02-15 更新（v1 提交 2017-10-10）；作者 11 人（arXiv 记录：Paulius Micikevicius, Sharan Narang, Jonah Alben, Gregory Diamos, Erich Elsen, David Garcia, Boris Ginsburg, Michael Houston, Oleksii Kuchaiev, Ganesh Venkatesh, Hao Wu）。OpenAlex 该记录类型 preprint、来源 arXiv。与 AdamW 相同，未能从可访问来源独立确认 ICLR 2018 会场，按 arXiv v3 引用。
- **相对已撤回首版的改动**：旧版写 “In International Conference on Learning Representations (ICLR), 2018.”；因会场未能从可访问来源复核，改为引用 arXiv:1710.03740v3, 2018。

## 4. 删除的条目 / Removed entry

- `zhang2019rmsnorm`（Biao Zhang, Rico Sennrich. *Root Mean Square Layer Normalization*. Advances in Neural Information Processing Systems (NeurIPS), 2019）：旧版参考文献列有该条，但正文从未引用（引用计数 0），正文也不讨论 RMSNorm。已在最终参考文献中删除。因不进入最终引用列表，本次未对其元数据做进一步核验。

## 5. 软件引用与利益披露 / Software citations and disclosure

- 最终参考文献包含两条软件引用：`Cabinet_BNN`（条目 7，本报告实验所用的语言模型测试平台）与 `Cabinet_hsh64`（条目 8，仅作为 HSH-64 编解码器背景）。两者均为 GitHub 公开仓库（MIT 许可证），所有者 GitHub 账号为 **Sauomore**，与本报告的代码仓库 `CARA-Attention` 相同。本报告按设计不署名作者；此处如实披露仓库归属，避免“自引”被误读为独立第三方工作。
- 两条软件条目均只写仓库实际名称与 `[computer software]`，不再使用旧版自拟的副标题；仓库的官方描述原文保留在上文逐条记录的“核验结论”中。
- 本报告实验**没有**使用 HSH-64 语义码：CARA 的哈希键来自测试平台的随机 64 位哈希缓冲，可训练的是 `param_shadow` 表。`Cabinet_hsh64` 只在相关工作/背景中被引用。
- 条目 7、8 的 Zenodo DOI `10.5281/zenodo.21721838` 出现在 `Cabinet_hsh64` 仓库的 homepage 字段中；该 Zenodo 记录本身未单独下载核验，故未写入正式参考文献条目。

## 6. 未核验或不确定事项 / What was not verified

- **OpenReview 一手页面**：被反爬/人机校验拦截，未直接读取；DBLP 反爬、Semantic Scholar 返回 429。旧版标为 ICLR 的 6 条（4、5、14、15、21、22）在正式报告中均按 arXiv 预印本引用，不声称会议会场。若以后能人工打开 OpenReview 确认会场，可再改为会议引用。
- **正式条目只用一手来源可核实的字段**：题名、作者、venue/预印本、年份、卷/页、DOI、arXiv 均来自官方会议/期刊页、Crossref 或 arXiv；OpenAlex 仅用于交叉检查。条目 1、6 的页码仅见于索引，故正式条目未列；条目 4、5、14、15、21、22 的会议会场未能一手确认，故只写 arXiv 预印本。
- **字符/拼写差异**：不同索引对作者姓名的大小写与变音符号处理不同（如 Łukasz Kaiser / Lukasz Kaiser、Hervé Jégou / Herve Jegou、Quentin De Laroussilhe / de Laroussilhe、Bo Wen / Wen Bo）。正式条目以官方会议页或 arXiv 记录为准，并在逐条“核验结论”中说明差异。
- **RoFormer 年份**：Crossref 的 published-print 为 2024-02（卷 568，文章号 127063）；OpenAlex 的 publication_year 标为 2023（可能对应在线优先版）。正式条目采用 Crossref 的卷期出版日期 2024。
- **未对论文内容本身的科学性作外部审查**：本清单只核验参考文献的书目信息（题名、作者、会场/期刊、年份、卷页、DOI/arXiv、软件仓库元数据），不构成对报告实验结果的独立复现或同行评议。

## 7. English summary

**Reference verification — summary.** All 22 entries in the final bibliography were checked on 25 December 2026 against a primary record reachable on that date: official NeurIPS/PMLR/JMLR/ACL Anthology pages, Crossref, the arXiv API, and the GitHub REST API for the two software repositories. OpenAlex was used only as a cross-check and is not the basis for any bibliographic field in the report. Every entry is cited in the text; no entry is listed without a citation and no citation lacks an entry. Compared with the withdrawn first version: (i) the RoFormer entry now cites the Neurocomputing 2024 journal version with its own author order and DOI (the earlier entry mixed the journal author list with the 2021 arXiv year and had the name order of Bo Wen wrong); (ii) the Charikar entry now carries the correct DOI 10.1145/509907.509965 and pages 380–388 — the nearby DOI 10.1145/509907.509980 belongs to a different STOC 2002 paper and is explicitly excluded; (iii) the uncited RMSNorm entry was removed; (iv) the two software entries now use the actual repository names Cabinet_BNN and Cabinet_hsh64 instead of editorial subtitles; (v) Binarized Neural Networks is cited in its NeurIPS 2016 version (title and author order as printed there), not the differing arXiv version; (vi) six entries whose venue could not be confirmed from a primary page reachable on the verification date — Performers (arXiv:2009.14794), Reformer (arXiv:2001.04451), ALiBi (arXiv:2108.12409), LoRA (arXiv:2106.09685), AdamW (arXiv:1711.05101v3) and Mixed Precision Training (arXiv:1710.03740v3) — are cited as arXiv preprints, with no conference venue claimed. Page ranges that appeared only in the OpenAlex index (entries 1 and 6) were omitted rather than included on the strength of an index alone. The two software repositories are owned by the same GitHub account (Sauomore) as the report's code repository; this is disclosed. The experiments use random hash buffers and the testbed's learnable param_shadow table, not the HSH-64 semantic codec. The verification checklist is maintained only in this repository file and its JSON companion; it is not printed in the report. This checklist verifies bibliographic metadata only; it is not a peer review or a replication of the experiments.

*Generated from `reference_verification.zh.json`; the same 22 entries appear in the English and Chinese editions of the report.*

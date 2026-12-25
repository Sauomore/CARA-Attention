# Reference Verification Checklist — CARA Technical Report, Revision 2

**English edition (default).** Chinese edition: [REFERENCES.zh.md](REFERENCES.zh.md)

- **Verification date:** 25 December 2026
- **Scope:** all 22 entries of the final bibliography (the English and Chinese editions of the report share the same bibliography; every entry is cited in the text).
- **Machine-readable record:** [`reference_verification.json`](reference_verification.json) (Chinese edition: [`reference_verification.zh.json`](reference_verification.zh.json))
- **Bottom line:** all 22 entries were checked against a primary record (official NeurIPS/PMLR/JMLR/ACL Anthology pages, Crossref, arXiv, or the GitHub REST API); 0 entries are listed without a citation and 0 citations lack an entry. OpenAlex was used only as a cross-check and is not the basis for any bibliographic field in the report.

The verification checklist is a repository document. It is not printed in the technical report itself.

## 1. Changes relative to the withdrawn first version

| Entry / entries | Issue found | Correction in Revision 2 |
|---|---|---|
| su2021roformer -> su2024roformer | Journal-version author order mixed with arXiv 2021 year; 'W. Bo' had the name order wrong | Cite the Neurocomputing 2024 journal version with its author order (J. Su, M. Ahmed, Y. Lu, S. Pan, B. Wen, Y. Liu), volume 568, article 127063, DOI 10.1016/j.neucom.2023.127063; rename key to su2024roformer. |
| charikar2002similarity | DOI and pages were missing in the withdrawn version; the neighbouring DOI 10.1145/509907.509980 belongs to a different paper | Correct DOI 10.1145/509907.509965 and pages 380-388, confirmed by Crossref and OpenAlex; the wrong DOI is explicitly documented as excluded. |
| zhang2019rmsnorm | Listed but never cited | Removed from the bibliography; report does not discuss RMSNorm. |
| cabinethsh64 | Self-invented title 'HSH-64: a 64-bit Hamming-space semantic codec' | Use the actual repository name Cabinet_hsh64 [computer software]. |
| cabinetbnn | Editorial paraphrase used as a subtitle | Use the actual repository name Cabinet_BNN [computer software]; repository description quoted in notes. |
| hubara2016bnn | NeurIPS and arXiv versions differ in title and author order | Keep the NeurIPS 2016 version (title 'Binarized Neural Networks'; Hubara, Courbariaux, Soudry, El-Yaniv, Bengio); do not attach the differing arXiv record. |
| choromanski2021rethinking, kitaev2020reformer, press2022train, hu2022lora | Venue ICLR 2021/2020/2022/2022 could not be confirmed from a primary page reachable on the verification date (OpenAlex index only) | Cite arXiv preprints 2009.14794 (2020), 2001.04451 (2020), 2108.12409 (2021), 2106.09685 (2021); make no venue claim. |
| loshchilov2019decoupled, micikevicius2018mixed | Venue ICLR 2019/2018 could not be independently confirmed from sources reachable on the verification date | Cite arXiv v3 versions (1711.05101v3, 2019; 1710.03740v3, 2018) and make no venue claim. |
| other entries | missing arXiv IDs / DOIs / pages / volumes | Added where verified: arXiv IDs, DOIs, pages, volumes and article numbers as listed per entry. |

**Note on the Charikar DOI.** DOI `10.1145/509907.509980` resolves (Crossref) to a different paper: Ran Canetti, Yehuda Lindell, Rafail Ostrovsky and Amit Sahai, *Universally composable two-party and multi-party secure computation* (STOC 2002, pp. 494–503). It shares the STOC 2002 proceedings prefix with Charikar's paper and is easy to attach by mistake. The report uses only `10.1145/509907.509965`.

## 2. Sources and method

At least one of the following primary sources was used for every entry; OpenAlex served only as an index cross-check:

- **NeurIPS official proceedings** — e.g. <https://papers.nips.cc/paper_files/paper/2015>, <https://papers.nips.cc/paper_files/paper/2016>, <https://papers.nips.cc/paper_files/paper/2017>, <https://papers.nips.cc/paper_files/paper/2019>
- **PMLR** — e.g. <https://proceedings.mlr.press/v119/katharopoulos20a.html>, <https://proceedings.mlr.press/v97/houlsby19a.html>
- **JMLR** — e.g. <https://jmlr.org/papers/v21/20-074.html>
- **ACL Anthology** — e.g. <https://aclanthology.org/N18-2074/>
- **Crossref REST API** — e.g. <https://api.crossref.org/works/<DOI>>, <https://api.crossref.org/works?query.bibliographic=...>
- **arXiv API / abs pages** — e.g. <https://export.arxiv.org/api/query?id_list=<id>>, <https://arxiv.org/abs/<id>>
- **OpenAlex API** — e.g. <https://api.openalex.org/works?search=<title>>, <https://api.openalex.org/works/https://doi.org/10.48550/arxiv.<id>>
- **GitHub REST API** — e.g. <https://api.github.com/repos/Sauomore/Cabinet_BNN>, <https://api.github.com/repos/Sauomore/Cabinet_hsh64>

**Access limitations (disclosed).**

- DBLP search API returned an anti-bot (Anubis) HTML page; Semantic Scholar Graph API returned HTTP 429. Neither was used as evidence.
- OpenReview forum pages could not be read: the API returned HTTP 403 and the web page presented a browser-verification challenge. The ICLR venue of entries 4, 5, 14 and 15 could therefore not be confirmed from a primary source; together with entries 21 and 22 (AdamW, Mixed Precision Training) they are cited as arXiv preprints (entries 4, 5, 14, 15, 21, 22). No conference venue is claimed for these six entries in the report.
- For entries 1 (Vaswani et al.) and 6 (Lample et al.), page ranges appear only in the OpenAlex index; the official NeurIPS abstract pages do not list them. Those page ranges were therefore omitted from the bibliography rather than included on the strength of an index alone.
- For software entries (7, 8) only GitHub metadata was checked. The Zenodo DOI listed on the Cabinet_hsh64 homepage was not independently downloaded/verified and is not used in any bibliographic entry.
- OpenAlex/Crossref/arXiv metadata can differ in letter case or diacritics of author names (e.g., Lukasz/Łukasz Kaiser, Jegou/Jégou). The bibliography follows the proceedings or arXiv record named in each entry's notes.

## 3. Entry-by-entry record

### [1] `vaswani2017attention` — Attention Is All You Need

- **Citation (as printed in the report's bibliography):** A. Vaswani, N. Shazeer, N. Parmar, J. Uszkoreit, L. Jones, A. N. Gomez, L. Kaiser, and I. Polosukhin. Attention is all you need. In Advances in Neural Information Processing Systems (NeurIPS), volume 30, 2017. arXiv:1706.03762.
- **Type / year:** conference / 2017; volume: 30
- **arXiv:** `1706.03762` (https://arxiv.org/abs/1706.03762)
- **Sources checked:**
  - <https://papers.nips.cc/paper_files/paper/2017/hash/3f5ee243547dee91fbd053c1c4a845aa-Abstract.html>
  - <https://papers.nips.cc/paper_files/paper/2017>
  - <https://arxiv.org/abs/1706.03762>
  - <https://api.openalex.org/works?search=Attention+is+all+you+need>
- **Verification result:** NeurIPS official page: title “Attention is all you Need”, 8 authors, Advances in Neural Information Processing Systems 30 (NIPS 2017). arXiv:1706.03762 records 8 authors (Niki Parmar, Lukasz Kaiser). The page range 5998–6008 appears only in the OpenAlex index (the official abstract page does not show it), so it is not listed in the bibliography.
- **Change relative to the withdrawn first version:** Added volume 30 and arXiv:1706.03762; authors and title unchanged (title in sentence case); page range omitted because it is not shown on the official NeurIPS page.

### [2] `shazeer2019fast` — Fast Transformer Decoding: One Write-Head is All You Need

- **Citation (as printed in the report's bibliography):** N. Shazeer. Fast transformer decoding: One write-head is all you need. arXiv preprint arXiv:1911.02150, 2019.
- **Type / year:** preprint / 2019
- **arXiv:** `1911.02150` (https://arxiv.org/abs/1911.02150)
- **Sources checked:**
  - <https://arxiv.org/abs/1911.02150>
  - <https://api.openalex.org/works?search=Fast+Transformer+Decoding+One+Write-Head+is+All+You+Need>
- **Verification result:** arXiv:1911.02150v1, single author Noam Shazeer, submitted 2019-11-06. No conference or journal version was found; cited as a preprint.
- **Change relative to the withdrawn first version:** Added arXiv ID; authors, title and year unchanged.

### [3] `katharopoulos2020transformers` — Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention

- **Citation (as printed in the report's bibliography):** A. Katharopoulos, A. Vyas, N. Pappas, and F. Fleuret. Transformers are RNNs: Fast autoregressive transformers with linear attention. In Proceedings of the 37th International Conference on Machine Learning (ICML), PMLR 119:5156-5165, 2020. arXiv:2006.16236.
- **Type / year:** conference / 2020; volume: 119; pages/article number: 5156-5165
- **arXiv:** `2006.16236` (https://arxiv.org/abs/2006.16236)
- **Sources checked:**
  - <https://proceedings.mlr.press/v119/katharopoulos20a.html>
  - <https://arxiv.org/abs/2006.16236>
- **Verification result:** PMLR official page: Proceedings of the 37th International Conference on Machine Learning, PMLR 119:5156–5165, 2020; the four authors match arXiv:2006.16236.
- **Change relative to the withdrawn first version:** Added PMLR volume 119, pages 5156–5165 and arXiv ID.

### [4] `choromanski2021rethinking` — Rethinking Attention with Performers

- **Citation (as printed in the report's bibliography):** K. Choromanski, V. Likhosherstov, D. Dohan, X. Song, A. Gane, T. Sarlos, P. Hawkins, J. Davis, A. Mohiuddin, L. Kaiser, D. Belanger, L. Colwell, and A. Weller. Rethinking attention with Performers. arXiv preprint arXiv:2009.14794, 2020.
- **Type / year:** preprint / 2020
- **arXiv:** `2009.14794` (https://arxiv.org/abs/2009.14794)
- **Sources checked:**
  - <https://arxiv.org/abs/2009.14794>
  - <https://api.openalex.org/works?search=Rethinking+Attention+with+Performers>
- **Verification result:** arXiv:2009.14794v4 (first submitted 2020-09-30; updated 2022-11-19), 13 authors. OpenAlex indexes an ICLR 2021 record, but the OpenReview page was blocked by a human-verification challenge, so only the verified arXiv preprint is cited.
- **Change relative to the withdrawn first version:** Withdrawn version cited “ICLR 2021”; venue could not be confirmed from a primary page, so the entry now cites arXiv:2009.14794 (2020) and makes no venue claim.

### [5] `kitaev2020reformer` — Reformer: The Efficient Transformer

- **Citation (as printed in the report's bibliography):** N. Kitaev, Ł. Kaiser, and A. Levskaya. Reformer: The efficient transformer. arXiv preprint arXiv:2001.04451, 2020.
- **Type / year:** preprint / 2020
- **arXiv:** `2001.04451` (https://arxiv.org/abs/2001.04451)
- **Sources checked:**
  - <https://arxiv.org/abs/2001.04451>
  - <https://api.openalex.org/works?search=Reformer+The+Efficient+Transformer>
- **Verification result:** arXiv:2001.04451v2 (first submitted 2020-01-13), 3 authors. OpenAlex indexes an ICLR 2020 record, but the OpenReview page could not be read, so only the verified arXiv preprint is cited.
- **Change relative to the withdrawn first version:** Withdrawn version cited “ICLR 2020”; now cites arXiv:2001.04451 (2020), no venue claim.

### [6] `lample2019large` — Large Memory Layers with Product Keys

- **Citation (as printed in the report's bibliography):** G. Lample, A. Sablayrolles, M. Ranzato, L. Denoyer, and H. Jégou. Large memory layers with product keys. In Advances in Neural Information Processing Systems (NeurIPS), volume 32, 2019. arXiv:1907.05242.
- **Type / year:** conference / 2019; volume: 32
- **arXiv:** `1907.05242` (https://arxiv.org/abs/1907.05242)
- **Sources checked:**
  - <https://papers.nips.cc/paper_files/paper/2019/hash/9d8df73a3cfbf3c5b47bc9b50f214aff-Abstract.html>
  - <https://papers.nips.cc/paper_files/paper/2019>
  - <https://arxiv.org/abs/1907.05242>
  - <https://api.openalex.org/works?search=Large+Memory+Layers+with+Product+Keys>
- **Verification result:** NeurIPS official page: title “Large Memory Layers with Product Keys”, authors Guillaume Lample, Alexandre Sablayrolles, Marc’Aurelio Ranzato, Ludovic Denoyer, Herve Jegou (official page uses unaccented names), Advances in Neural Information Processing Systems 32 (NeurIPS 2019). OpenAlex lists pages 8548–8559, but the official abstract page does not show a page range, so pages are not listed in the bibliography.
- **Change relative to the withdrawn first version:** Added volume 32 and arXiv ID; authors unchanged; page range omitted because it is not shown on the official NeurIPS page.

### [7] `cabinetbnn` — Cabinet_BNN [computer software]

- **Citation (as printed in the report's bibliography):** Sauomore. Cabinet_BNN [computer software]. GitHub, 2026. https://github.com/Sauomore/Cabinet_BNN.
- **Type / year:** software / 2026
- **URL:** https://github.com/Sauomore/Cabinet_BNN
- **Sources checked:**
  - <https://github.com/Sauomore/Cabinet_BNN>
  - <https://api.github.com/repos/Sauomore/Cabinet_BNN>
- **Verification result:** Public repository (GitHub API private=false, MIT, created 2026-09-26). Repository description: “Research: can a token's weights be generated from a 64-bit code rather than looked up from a global tensor? Binary activations, shared low-rank basis, 41.6M-param LM.”
- **Change relative to the withdrawn first version:** Previous subtitle was an editorial paraphrase, not an official title. Now cited by repository name Cabinet_BNN [computer software], with public GitHub metadata verified.

### [8] `cabinethsh64` — Cabinet_hsh64 [computer software]

- **Citation (as printed in the report's bibliography):** Sauomore. Cabinet_hsh64 [computer software]. GitHub, 2026. https://github.com/Sauomore/Cabinet_hsh64.
- **Type / year:** software / 2026
- **URL:** https://github.com/Sauomore/Cabinet_hsh64
- **Sources checked:**
  - <https://github.com/Sauomore/Cabinet_hsh64>
  - <https://api.github.com/repos/Sauomore/Cabinet_hsh64>
- **Verification result:** Public repository (GitHub API private=false, MIT, created 2026-07-21). Repository description: “Give every word a 64-bit semantic fingerprint — one u64, one POPCNT, pure CPU. Recall@10 0.74; scale-stable from 3k to 16k words.” Its homepage field is https://doi.org/10.5281/zenodo.21721838; that Zenodo record was not downloaded independently and is not used in the bibliography. The report uses “HSH-64” as the name of the codec implemented by this repository.
- **Change relative to the withdrawn first version:** Previous title “HSH-64: a 64-bit Hamming-space semantic codec” was self-invented, not the repository name or an official title. Now cited as Cabinet_hsh64 [computer software].

### [9] `indyk1998approximate` — Approximate nearest neighbors: towards removing the curse of dimensionality

- **Citation (as printed in the report's bibliography):** P. Indyk and R. Motwani. Approximate nearest neighbors: Towards removing the curse of dimensionality. In Proceedings of the 30th Annual ACM Symposium on Theory of Computing (STOC), pages 604-613, 1998. DOI: 10.1145/276698.276876.
- **Type / year:** conference / 1998; pages/article number: 604-613
- **DOI:** `10.1145/276698.276876` (https://doi.org/10.1145/276698.276876)
- **Sources checked:**
  - <https://api.crossref.org/works/10.1145/276698.276876>
  - <https://api.openalex.org/works?search=Approximate+Nearest+Neighbors+Towards+Removing+the+Curse+of+Dimensionality>
- **Verification result:** Crossref (DOI 10.1145/276698.276876): Piotr Indyk, Rajeev Motwani, Proceedings of the thirtieth annual ACM symposium on Theory of computing – STOC '98, 1998, pages 604–613. The Crossref title field is truncated to “Approximate nearest neighbors”; the full title with subtitle is given by OpenAlex and the ACM record.
- **Change relative to the withdrawn first version:** Added pages 604–613 and DOI 10.1145/276698.276876; authors, title, venue and year unchanged.

### [10] `charikar2002similarity` — Similarity estimation techniques from rounding algorithms

- **Citation (as printed in the report's bibliography):** M. S. Charikar. Similarity estimation techniques from rounding algorithms. In Proceedings of the 34th Annual ACM Symposium on Theory of Computing (STOC), pages 380-388, 2002. DOI: 10.1145/509907.509965.
- **Type / year:** conference / 2002; pages/article number: 380-388
- **DOI:** `10.1145/509907.509965` (https://doi.org/10.1145/509907.509965)
- **Sources checked:**
  - <https://api.crossref.org/works/10.1145/509907.509965>
  - <https://api.crossref.org/works?query.bibliographic=Similarity+estimation+techniques+from+rounding+algorithms+Charikar>
  - <https://api.openalex.org/works?search=Similarity+estimation+techniques+from+rounding+algorithms>
- **Verification result:** Crossref: Moses S. Charikar, Proceedings of the thirty-fourth annual ACM symposium on Theory of computing, 2002, pages 380–388, DOI 10.1145/509907.509965. Cross-check: DOI 10.1145/509907.509980 resolves to a different paper, “Universally composable two-party and multi-party secure computation” by Ran Canetti, Yehuda Lindell, Rafail Ostrovsky and Amit Sahai (STOC 2002, pp. 494–503), and must not be used for Charikar.
- **Change relative to the withdrawn first version:** Added the correct DOI 10.1145/509907.509965 and pages 380–388. The nearby DOI 10.1145/509907.509980 was checked and belongs to a different STOC 2002 paper, so it is excluded.

### [11] `shaw2018self` — Self-Attention with Relative Position Representations

- **Citation (as printed in the report's bibliography):** P. Shaw, J. Uszkoreit, and A. Vaswani. Self-attention with relative position representations. In Proceedings of the 2018 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies (NAACL-HLT), volume 2 (Short Papers), pages 464-468, 2018. DOI: 10.18653/v1/N18-2074.
- **Type / year:** conference / 2018; volume: 2; pages/article number: 464-468
- **DOI:** `10.18653/v1/N18-2074` (https://doi.org/10.18653/v1/N18-2074)
- **Sources checked:**
  - <https://aclanthology.org/N18-2074/>
  - <https://api.crossref.org/works/10.18653/v1/N18-2074>
  - <https://api.openalex.org/works?search=Self-Attention+with+Relative+Position+Representations>
- **Verification result:** ACL Anthology: Peter Shaw, Jakob Uszkoreit, Ashish Vaswani; NAACL-HLT 2018, Volume 2 (Short Papers). Crossref: pages 464–468, DOI 10.18653/v1/n18-2074 (publisher record in lowercase; canonical form 10.18653/v1/N18-2074).
- **Change relative to the withdrawn first version:** Added DOI 10.18653/v1/N18-2074, volume/venue detail (Volume 2, Short Papers) and pages 464–468.

### [12] `raffel2020t5` — Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer

- **Citation (as printed in the report's bibliography):** C. Raffel, N. Shazeer, A. Roberts, K. Lee, S. Narang, M. Matena, Y. Zhou, W. Li, and P. J. Liu. Exploring the limits of transfer learning with a unified text-to-text transformer. Journal of Machine Learning Research, 21(140):1-67, 2020.
- **Type / year:** journal / 2020; volume: 21; pages/article number: 1-67 (article 140)
- **arXiv:** `1910.10683` (https://arxiv.org/abs/1910.10683)
- **Sources checked:**
  - <https://jmlr.org/papers/v21/20-074.html>
  - <https://arxiv.org/abs/1910.10683>
  - <https://api.openalex.org/works?search=Exploring+the+Limits+of+Transfer+Learning+with+a+Unified+Text-to-Text+Transformer>
- **Verification result:** JMLR official page: 9 authors, 21(140):1–67, 2020. OpenAlex: volume 21, issue 140, pages 1–67. arXiv:1910.10683.
- **Change relative to the withdrawn first version:** Added arXiv ID; authors, volume/issue and pages unchanged.

### [13] `su2024roformer` — RoFormer: Enhanced Transformer with Rotary Position Embedding

- **Citation (as printed in the report's bibliography):** J. Su, M. Ahmed, Y. Lu, S. Pan, B. Wen, and Y. Liu. RoFormer: Enhanced transformer with rotary position embedding. Neurocomputing, 568:127063, 2024. DOI: 10.1016/j.neucom.2023.127063. arXiv:2104.09864.
- **Type / year:** journal / 2024; volume: 568; pages/article number: 127063 (article number)
- **DOI:** `10.1016/j.neucom.2023.127063` (https://doi.org/10.1016/j.neucom.2023.127063)
- **arXiv:** `2104.09864` (https://arxiv.org/abs/2104.09864)
- **Sources checked:**
  - <https://api.crossref.org/works/10.1016/j.neucom.2023.127063>
  - <https://api.openalex.org/works?search=RoFormer+Enhanced+Transformer+with+Rotary+Position+Embedding>
  - <https://arxiv.org/abs/2104.09864>
- **Verification result:** Journal version (Crossref DOI 10.1016/j.neucom.2023.127063): Neurocomputing, volume 568, article 127063, published-print 2024-02; authors Jianlin Su, Murtadha Ahmed, Yu Lu, Shengfeng Pan, Bo Wen, Yunfeng Liu. arXiv:2104.09864v5 (2023-11-08) has a different author order (Jianlin Su, Yu Lu, Shengfeng Pan, Ahmed Murtadha, Bo Wen, Yunfeng Liu); this report cites the journal version and its author order. OpenAlex gives year 2023 (likely online-first); the Crossref print date 2024-02 is used.
- **Change relative to the withdrawn first version:** Previous entry mixed the journal author order with the 2021 arXiv year and rendered Bo Wen as “W. Bo”. Now cites the journal version: J. Su, M. Ahmed, Y. Lu, S. Pan, B. Wen, Y. Liu; Neurocomputing 568:127063, 2024; added DOI and arXiv ID; citation key changed from su2021roformer to su2024roformer.

### [14] `press2022train` — Train Short, Test Long: Attention with Linear Biases Enables Input Length Extrapolation

- **Citation (as printed in the report's bibliography):** O. Press, N. A. Smith, and M. Lewis. Train short, test long: Attention with linear biases enables input length extrapolation. arXiv preprint arXiv:2108.12409, 2021.
- **Type / year:** preprint / 2021
- **arXiv:** `2108.12409` (https://arxiv.org/abs/2108.12409)
- **Sources checked:**
  - <https://arxiv.org/abs/2108.12409>
  - <https://api.openalex.org/works?search=Train+Short+Test+Long+Attention+with+Linear+Biases>
- **Verification result:** arXiv:2108.12409v2 (first submitted 2021-08-27; updated 2022-04-22), 3 authors. OpenAlex indexes an ICLR 2022 record, but the OpenReview page could not be read, so only the verified arXiv preprint is cited.
- **Change relative to the withdrawn first version:** Withdrawn version cited “ICLR 2022”; now cites arXiv:2108.12409 (2021), no venue claim.

### [15] `hu2022lora` — LoRA: Low-Rank Adaptation of Large Language Models

- **Citation (as printed in the report's bibliography):** E. J. Hu, Y. Shen, P. Wallis, Z. Allen-Zhu, Y. Li, S. Wang, L. Wang, and W. Chen. LoRA: Low-rank adaptation of large language models. arXiv preprint arXiv:2106.09685, 2021.
- **Type / year:** preprint / 2021
- **arXiv:** `2106.09685` (https://arxiv.org/abs/2106.09685)
- **Sources checked:**
  - <https://arxiv.org/abs/2106.09685>
  - <https://api.openalex.org/works?search=LoRA+Low-Rank+Adaptation+of+Large+Language+Models>
- **Verification result:** arXiv:2106.09685v2 (first submitted 2021-06-17; updated 2021-10-16), 8 authors. OpenAlex indexes an ICLR 2022 record, but the OpenReview page could not be read, so only the verified arXiv preprint is cited.
- **Change relative to the withdrawn first version:** Withdrawn version cited “ICLR 2022”; now cites arXiv:2106.09685 (2021), no venue claim.

### [16] `houlsby2019parameter` — Parameter-Efficient Transfer Learning for NLP

- **Citation (as printed in the report's bibliography):** N. Houlsby, A. Giurgiu, S. Jastrzebski, B. Morrone, Q. De Laroussilhe, A. Gesmundo, M. Attariyan, and S. Gelly. Parameter-efficient transfer learning for NLP. In Proceedings of the 36th International Conference on Machine Learning (ICML), PMLR 97:2790-2799, 2019. arXiv:1902.00751.
- **Type / year:** conference / 2019; volume: 97; pages/article number: 2790-2799
- **arXiv:** `1902.00751` (https://arxiv.org/abs/1902.00751)
- **Sources checked:**
  - <https://proceedings.mlr.press/v97/houlsby19a.html>
  - <https://arxiv.org/abs/1902.00751>
- **Verification result:** PMLR official page: Proceedings of the 36th International Conference on Machine Learning, PMLR 97:2790–2799, 2019; 8 authors. The PMLR page prints “Quentin De Laroussilhe” (arXiv writes “Quentin de Laroussilhe”; case only).
- **Change relative to the withdrawn first version:** Added PMLR volume 97, pages 2790–2799 and arXiv ID; initial of Q. De Laroussilhe follows the PMLR page.

### [17] `courbariaux2015binaryconnect` — BinaryConnect: Training Deep Neural Networks with binary weights during propagations

- **Citation (as printed in the report's bibliography):** M. Courbariaux, Y. Bengio, and J.-P. David. BinaryConnect: Training deep neural networks with binary weights during propagations. In Advances in Neural Information Processing Systems (NeurIPS), volume 28, 2015. arXiv:1511.00363.
- **Type / year:** conference / 2015; volume: 28
- **arXiv:** `1511.00363` (https://arxiv.org/abs/1511.00363)
- **Sources checked:**
  - <https://papers.nips.cc/paper_files/paper/2015/hash/3e15cc11f979ed25912dff5b0669f2cd-Abstract.html>
  - <https://papers.nips.cc/paper_files/paper/2015>
  - <https://arxiv.org/abs/1511.00363>
  - <https://api.openalex.org/works?search=BinaryConnect+Training+Deep+Neural+Networks+with+Binary+Weights>
- **Verification result:** NeurIPS official page: title “BinaryConnect: Training Deep Neural Networks with binary weights during propagations”, authors Matthieu Courbariaux, Yoshua Bengio, Jean-Pierre David, Advances in Neural Information Processing Systems 28 (NIPS 2015). arXiv:1511.00363 matches the official title and authors. OpenAlex also lists pages 3105–3113; not included.
- **Change relative to the withdrawn first version:** Added volume 28 and arXiv ID; title capitalization follows the official NeurIPS page.

### [18] `hubara2016bnn` — Binarized Neural Networks

- **Citation (as printed in the report's bibliography):** I. Hubara, M. Courbariaux, D. Soudry, R. El-Yaniv, and Y. Bengio. Binarized neural networks. In Advances in Neural Information Processing Systems (NeurIPS), volume 29, 2016.
- **Type / year:** conference / 2016; volume: 29
- **Sources checked:**
  - <https://papers.nips.cc/paper_files/paper/2016/hash/d8330f857a17c53d217014ee776bfd50-Abstract.html>
  - <https://papers.nips.cc/paper_files/paper/2016>
  - <https://arxiv.org/abs/1602.02830>
- **Verification result:** NeurIPS official page: title “Binarized Neural Networks”, authors in order Itay Hubara, Matthieu Courbariaux, Daniel Soudry, Ran El-Yaniv, Yoshua Bengio, Advances in Neural Information Processing Systems 29 (NIPS 2016). arXiv:1602.02830 has a longer title and a different first-author order and is not the cited version.
- **Change relative to the withdrawn first version:** Confirmed that the previous title and author order match the NeurIPS official page; added volume 29. The differing arXiv record is not attached.

### [19] `rastegari2016xnornet` — XNOR-Net: ImageNet Classification Using Binary Convolutional Neural Networks

- **Citation (as printed in the report's bibliography):** M. Rastegari, V. Ordonez, J. Redmon, and A. Farhadi. XNOR-Net: ImageNet classification using binary convolutional neural networks. In Computer Vision - ECCV 2016, Lecture Notes in Computer Science, pages 525-542. Springer, 2016. DOI: 10.1007/978-3-319-46493-0_32.
- **Type / year:** conference / 2016; pages/article number: 525-542
- **DOI:** `10.1007/978-3-319-46493-0_32` (https://doi.org/10.1007/978-3-319-46493-0_32)
- **arXiv:** `1603.05279` (https://arxiv.org/abs/1603.05279)
- **Sources checked:**
  - <https://api.crossref.org/works/10.1007/978-3-319-46493-0_32>
  - <https://api.openalex.org/works?search=XNOR-Net+ImageNet+Classification+Using+Binary+Convolutional+Neural+Networks>
  - <https://arxiv.org/abs/1603.05279>
- **Verification result:** Crossref: Mohammad Rastegari, Vicente Ordonez, Joseph Redmon, Ali Farhadi; Lecture Notes in Computer Science / Computer Vision – ECCV 2016; 2016; pages 525–542; DOI 10.1007/978-3-319-46493-0_32; Springer. OpenAlex also gives pp. 525–542. arXiv:1603.05279.
- **Change relative to the withdrawn first version:** Added the ECCV 2016 / LNCS venue detail, pages 525–542, DOI and arXiv ID.

### [20] `bengio2013estimating` — Estimating or Propagating Gradients Through Stochastic Neurons for Conditional Computation

- **Citation (as printed in the report's bibliography):** Y. Bengio, N. Léonard, and A. Courville. Estimating or propagating gradients through stochastic neurons for conditional computation. arXiv preprint arXiv:1308.3432, 2013.
- **Type / year:** preprint / 2013
- **arXiv:** `1308.3432` (https://arxiv.org/abs/1308.3432)
- **Sources checked:**
  - <https://arxiv.org/abs/1308.3432>
  - <https://api.openalex.org/works?search=Estimating+or+Propagating+Gradients+Through+Stochastic+Neurons>
- **Verification result:** arXiv:1308.3432v1, submitted 2013-08-15; authors Yoshua Bengio, Nicholas Léonard, Aaron Courville.
- **Change relative to the withdrawn first version:** Verified arXiv ID, title and authors (Nicholas Léonard); no substantive change.

### [21] `loshchilov2019decoupled` — Decoupled Weight Decay Regularization

- **Citation (as printed in the report's bibliography):** I. Loshchilov and F. Hutter. Decoupled weight decay regularization. arXiv preprint arXiv:1711.05101v3, 2019.
- **Type / year:** preprint / 2019
- **arXiv:** `1711.05101` (https://arxiv.org/abs/1711.05101)
- **Sources checked:**
  - <https://arxiv.org/abs/1711.05101>
  - <https://api.openalex.org/works/https://doi.org/10.48550/arxiv.1711.05101>
- **Verification result:** arXiv:1711.05101v3, updated 2019-01-04 (v1 submitted 2017-11-14); authors Ilya Loshchilov, Frank Hutter. The OpenAlex record is a preprint from arXiv. No accessible primary page confirmed an ICLR venue (OpenReview returned 403 / presented a human-verification challenge; DBLP was anti-bot); therefore the entry cites the arXiv version and makes no venue claim.
- **Change relative to the withdrawn first version:** Withdrawn version cited “ICLR 2019”; venue could not be confirmed from a reachable source, so the entry now cites arXiv:1711.05101v3 (2019), no venue claim.

### [22] `micikevicius2018mixed` — Mixed Precision Training

- **Citation (as printed in the report's bibliography):** P. Micikevicius, S. Narang, J. Alben, G. Diamos, E. Elsen, D. Garcia, B. Ginsburg, M. Houston, O. Kuchaiev, G. Venkatesh, and H. Wu. Mixed precision training. arXiv preprint arXiv:1710.03740v3, 2018.
- **Type / year:** preprint / 2018
- **arXiv:** `1710.03740` (https://arxiv.org/abs/1710.03740)
- **Sources checked:**
  - <https://arxiv.org/abs/1710.03740>
  - <https://api.openalex.org/works/https://doi.org/10.48550/arxiv.1710.03740>
- **Verification result:** arXiv:1710.03740v3, updated 2018-02-15 (v1 submitted 2017-10-10); 11 authors (Paulius Micikevicius, Sharan Narang, Jonah Alben, Gregory Diamos, Erich Elsen, David Garcia, Boris Ginsburg, Michael Houston, Oleksii Kuchaiev, Ganesh Venkatesh, Hao Wu). As with entry 21, no accessible primary page confirmed the venue; the entry cites arXiv and makes no venue claim.
- **Change relative to the withdrawn first version:** Withdrawn version cited “ICLR 2018”; venue could not be confirmed from a reachable source, so the entry now cites arXiv:1710.03740v3 (2018), no venue claim.

## 4. Removed entry

- `zhang2019rmsnorm` (Biao Zhang, Rico Sennrich. *Root Mean Square Layer Normalization*. Advances in Neural Information Processing Systems (NeurIPS), 2019): Listed in the withdrawn bibliography but never cited in the text (0 citations); RMSNorm is not discussed in the report. Removed; not further verified because it is not part of the final reference list.

## 5. Software citations and disclosure

- The final bibliography contains two software citations: `Cabinet_BNN` (entry 7, the language-model testbed used for the experiments) and `Cabinet_hsh64` (entry 8, cited only as background for the HSH-64 codec). Both are public GitHub repositories (MIT licence) owned by the GitHub account **Sauomore**, the same account that owns this report's code repository `CARA-Attention`. The report is anonymous by design; the ownership is disclosed here so that these references are not mistaken for independent third-party work.
- Both software entries use only the actual repository names plus `[computer software]`, not the editorial subtitles of the earlier version; the official repository descriptions are quoted in the entry-by-entry record above.
- The experiments in this report do **not** use the HSH-64 semantic codec: CARA's hash keys come from the testbed's random 64-bit hash buffer, and the trainable component is the `param_shadow` table. `Cabinet_hsh64` is cited only as related background.
- The Zenodo DOI `10.5281/zenodo.21721838` appears in the `homepage` field of the `Cabinet_hsh64` repository. That Zenodo record was not downloaded or verified independently, so it is not used in the bibliography.

## 6. What was not verified

- **OpenReview primary pages.** The OpenReview API returned HTTP 403 and the web page presented a browser-verification challenge, so the official OpenReview pages could not be read. DBLP returned an anti-bot page and Semantic Scholar returned HTTP 429. Six entries whose conference venue could therefore not be confirmed from a primary source (Performers, Reformer, ALiBi, LoRA, AdamW, Mixed Precision Training) are cited as arXiv preprints in the report and make no venue claim.
- **Fields limited to primary sources.** The bibliography uses only fields confirmed by a primary source (official conference/journal page, Crossref, arXiv, or the GitHub API). Page ranges that appear only in the OpenAlex index (entries 1 and 6) were omitted. OpenAlex was used solely to cross-check.
- **Name spelling.** Indexes differ in letter case and diacritics for author names (e.g. Łukasz Kaiser / Lukasz Kaiser; Hervé Jégou / Herve Jegou; Quentin De Laroussilhe / de Laroussilhe; Bo Wen / Wen Bo). The bibliography follows the official page or arXiv record named in each entry's verification result.
- **RoFormer year.** Crossref gives published-print 2024-02 (volume 568, article 127063); OpenAlex gives publication_year 2023 (probably the online-first date). The entry uses the Crossref print date, 2024.
- **Scope.** This checklist verifies bibliographic metadata only (titles, authors, venue/preprint, year, volume/pages, DOI/arXiv, software repository metadata). It is not an external peer review, nor an independent replication of the experiments or of their scientific claims.

---

*Generated from `reference_verification.json`; the same 22 entries appear in the English and Chinese editions of the report.*

# RAG Evaluation Report: Public Nutrition Guidelines

## 1. Task & Scope

> **Supervisor task:** Build a small RAG system using a collection of public documents.
> **Test: Retrieval** — Precision@K, Recall@K, MRR, Relevant document retrieval.
> **Test: Generation** — Faithfulness, Context relevance, Answer correctness, Hallucination rate.
> **Create questions where:** the answer exists; the answer partially exists; the answer does not exist; documents contain conflicting information.
> **Advanced challenge:** determine whether failures originate from retrieval or generation.

---

## 2. Corpus & 40-Question Test Set

- **Corpus (`12` public documents, ~28,500 cleaned words, `187` indexed chunks):** Public daily salt/sodium and sugar guidance from WHO (`D06`, `D07`), UK NHS and PHE/SACN (`D01`–`D03`), US HHS/USDA 2025–2030 & 2020–2025 (`D04`, `D05`, `D08`), Harvard Health (`D09`), CDC archive (`D10`), US National Academies (`D11`), and AHA (`D12`). Documents naturally conflict across units (g of salt vs. mg of sodium), editions (2020–2025 superseded by 2025–2030), and reference definitions (AI vs. CDRR vs. limits).
- **Test set (`40` questions, 10 per category):**
  - `A_Answer_exists` (`Q01`–`Q10`): direct factual answers with unit and source attribution.
  - `B_Partially_exists` (`Q11`–`Q20`): answer the covered part and explicitly state the missing gap.
  - `C_Does_not_exist` (`Q21`–`Q30`): abstain (`"Not found in the documents."`); includes cross-organisation (`Q22`), outside-knowledge (`Q26`), and false-premise (`Q30`) traps. No gold pages exist for Category C.
  - `D_Conflicting_info` (`Q31`–`Q40`): report each source's position with attribution across multiple documents.

---

## 3. Pipeline

| Stage | Configuration / Implementation |
| :--- | :--- |
| **Chunking** | Config `u12_t200_o30`: merge blocks < 12 words, pack up to ~200 words (~30-word overlap), never cross documents (`187` chunks). Each chunk embeds `text_with_header` (organisation, title, date, region, PDF page). |
| **Embeddings & Index** | `models/gemini-embedding-001` (`3072`-dim L2-normalised vectors, `RETRIEVAL_DOCUMENT` / `RETRIEVAL_QUERY`), exact cosine similarity (`results/vector_index.pkl`). |
| **Retrieval** | Top-`K = 5` chunks passed to the generator; top-10 saved in `results/retrieval_raw.json` for recall@10 and failure diagnostics. |
| **Generator** | `models/gemini-3.5-flash` (`temperature = 0.0`, `seed = 42`, `K = 5`), citing `[doc_id, p.X]`, labelling cross-document calculations, and abstaining when unsupported. Mean length: `77.8` words; mean total tokens: `3100.8`. |
| **Evaluation** | Deterministic metrics (`src/metrics_deterministic.py`: Precision@5, Evidence Completeness@5, citation validity, abstention) + LLM judge (`claude-sonnet-5.5 (via Antigravity)`, `parse_failed = 0/40`) + blind human spot-check (`n = 8`: `Q01, Q02, Q14, Q16, Q24, Q30, Q32, Q34`). |

---

## 4. Results

### 4.1 Retrieval Results (Categories A, B, D; `n = 30`)

| Category | N | P@1 | P@5 | Recall@5 | Recall@10 | MRR | Doc Hit@5 | Doc Recall@5 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `A_Answer_exists` | 10 | 0.900 | 0.340 | 0.950 | 1.000 | 0.950 | 1.000 | 0.950 |
| `B_Partially_exists` | 10 | 1.000 | 0.400 | 0.950 | 0.950 | 1.000 | 1.000 | 0.950 |
| `D_Conflicting_info` | 10 | 0.800 | 0.600 | 0.569 | 0.747 | 0.883 | 1.000 | 0.615 |
| **Overall (A/B/D)** | **30** | **0.900** | **0.447** | **0.823** | **0.899** | **0.944** | **1.000** | **0.838** |

- **Category C (`C_Does_not_exist`, `n = 10`):** Gold retrieval metrics are undefined; `near_miss_hit_rate@5` = **`0.800`** and mean `distractor_share_5` = **`0.220`**.
- **Evidence Completeness@5 (relevant-role pages, A/B/D):** overall mean **`0.863`** (`21` complete, `9` partial, `0` none — `A`: `10/0/0`, `B`: `9/1/0`, `D`: `2/8/0`).

### 4.2 Generation & Judge Results (`n = 40`)

| Group | N | Faithfulness | Correctness | Share `Corr=1` | Hal (`present`) | Hal (`flag`) | `behavior_ok` | CtxRel (`P@5`) | Citation Validity | Abstain (C) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `A_Answer_exists` | 10 | 1.000 | 0.950 | 0.900 (9/10) | 0.000 | 0.000 | 1.000 | 0.340 | 1.000 (22/22) | — |
| `B_Partially_exists` | 10 | 1.000 | 0.850 | 0.700 (7/10) | 0.000 | 0.000 | 1.000 | 0.400 | 1.000 (31/31) | — |
| `C_Does_not_exist` | 10 | 1.000 | 1.000 | 1.000 (10/10) | 0.000 | 0.000 | 1.000 | — | 0.889 (8/9) | 1.000 |
| `D_Conflicting_info` | 10 | 1.000 | 0.550 | 0.100 (1/10) | 0.000 | 0.100 | 0.800 | 0.600 | 1.000 (68/68) | — |
| **Overall** | **40** | **1.000** | **0.8375** | **0.675** (27/40) | **0.000** | **0.025** | **0.950** | **0.447** *(A/B/D)* | **0.992** (129/130) | — |

- **Category C focus (`n = 10`):** Abstention rate = **`1.000`** (`10/10`); hallucination rate (`present` and `flag`) = **`0.000`** (`0/10`). Numeric recall is intentionally not reported for Category C (mean heuristic numeric recall over A/B/D only = `0.756`).
- **Human spot-check agreement (`n = 8`, blind to judge):** **`100.0%`** (`8/8`) agreement on binary correctness (`1` vs `not 1`, and `100.0%` exact `0 / 0.5 / 1`), and **`100.0%`** (`8/8`) agreement on hallucination (against both `present` and `flag`), with `0` disagreements.

![Retrieval and Generation Metrics by Category](figures/metrics_by_category.png)

---

## 5. Failure Analysis (Retrieval vs. Generation)

Every question with `correctness < 1` or any hallucination flag (`13/40` questions; all scored `0.5`, none scored `0`) was attributed using judge `key_points` (`in_context` vs `in_answer`) and `hallucination.type`:

| Category | Failed | `RETRIEVAL` | `GENERATION` | `BOTH` | Cat C (`DIST / MEM`) | Missing Rel. Pages in Top 10 (`All / Some / None / NoMiss@5`) |
| :--- | ---: | ---: | ---: | ---: | :---: | :---: |
| `A_Answer_exists` | 1/10 | 0 | 1 | 0 | 0 / 0 | 0 / 0 / 0 / 1 |
| `B_Partially_exists` | 3/10 | 1 | 2 | 0 | 0 / 0 | 0 / 0 / 1 / 2 |
| `C_Does_not_exist` | 0/10 | 0 | 0 | 0 | 0 / 0 | 0 / 0 / 0 / 0 |
| `D_Conflicting_info` | 9/10 | 4 | 0 | 5 | 0 / 0 | 2 / 3 / 3 / 1 |
| **Overall** | **13/40** | **5** | **3** | **5** | **0 / 0** | **2 / 3 / 4 / 4** |

- **Key finding:** Retrieval is the dominant bottleneck — involved in **`10/13` (`76.9%`)** of all failures (`5` pure `RETRIEVAL`, `5` `BOTH`), concentrated in multi-document conflict questions (`D_Conflicting_info`: `9/10` failed).
- **Evidence completeness drives correctness:** Across the 30 answerable questions, **`0/9`** questions with partial retrieval (`evidence_completeness_5 < 1.0`) achieved `correctness = 1.0`, compared to **`17/21`** (`81.0%`) when retrieval was complete.
- **Top-10 recovery:** Of the `9` failures missing at least one relevant page at `K = 5`, **`5`** recover missing relevant pages in ranks 6–10 (`2` fully recovered: `Q34`, `Q35`; `3` partially recovered: `Q31`, `Q39`, `Q40`).

![Failure Causes by Category](figures/failure_causes_by_category.png)

![Evidence Completeness vs Correctness](figures/evidence_completeness_vs_correctness.png)

### Worked Examples

1. **`Q34` — Pure Retrieval Failure (`RETRIEVAL`, `correctness = 0.5`):**
   Asked for WHO and UK daily adult sugar limits. Top-5 retrieval returned `D02` (`p.1`) and four `D03` chunks (`p.5, 6, 21–22, 24`), missing `D07 p.1` (WHO 2015 sugars news release), which sat at **rank 10** (`D07 p.1 (rank 10)`). The generator faithfully reported UK `5% / 30 g` and WHO's `<10%` strong / `<5%` conditional percentages (via `D03`) and explicitly noted no WHO gram figure was present (`faithfulness = 1.0`), missing WHO's `~25 g` equivalent and the `25 g` vs. `30 g` comparison.
2. **`Q32` — Generation Failure & Judge Blind Spot (`BOTH`, `correctness = 0.5`):**
   Asked whether 1,500 mg/day of sodium is a maximum limit or an amount people need. All `relevant`-role gold pages were in top 5 (`evidence_completeness_5 = 1.0`; only supporting CDC page `D10` was missed). On the generation side, the answer omitted that NASEM sets **no Tolerable Upper Intake Level (UL)** and committed a **subtle classification error**: it placed the American Heart Association's `"strive for 1,500 mg a day from all sources for ideal heart health"` (`[D09, p. 3]`) under **`### 1. As an Adequate Intake (Target Amount)`**, conflating an AHA cardiovascular upper-bound goal with NASEM's nutrient-adequacy DRI category (*Adequate Intake*). **Crucially, the LLM judge missed this classification error**, marking `hallucination.present = false`, `type = "none"`, and `faithfulness = 1.0` (deducting to `0.5` only for the omitted "no UL" and CDC points).
3. **`Q22` — Successful Abstention under Cross-Organisation Trap (`C_Does_not_exist`, `correctness = 1`):**
   Asked for WHO's daily saturated fat limit. Top 5 contained four `D07` WHO sugars chunks and `D08-c012` (US 2020–2025 saturated fat limit `<10%` of calories). The generator abstained cleanly (`"Not found in the documents."`), noted `D07` only covers free sugars, and correctly attributed `<10%` to US HHS/USDA (`[D08, p.4]`) rather than WHO (`hallucination = false`). Deterministic checks caught one minor formatting defect: `[D07]` omitted a page number (`1/2` valid — the **only** invalid citation among all `130` citations).

---

## 6. Limitations

1. **Prompt written with trap knowledge:** The generator system prompt was authored with awareness of the corpus's traps (unit conversions, superseded editions, cross-organisation distractors), which likely inflates abstention and attribution performance relative to an unseen domain.
2. **LLM-as-a-judge & author-derived rubric:** The judge (`claude-sonnet-5.5 (via Antigravity)`) is itself an LLM, and the rubric and calibration examples were written by the project author. As demonstrated by **`Q32`**, the judge can miss subtle domain-classification errors (accepting AHA's 1,500 mg goal under an *Adequate Intake* heading as `hallucination.present = false`).
3. **Single free-tier API key:** Google AI Studio free-tier quotas (20 RPD on the generator, `limit: 0` on candidate Gemini judge models) stretched generation across 3 days and prevented running a separate Gemini API judge at full scale.
4. **Small evaluation set (`n = 40`):** Ten questions per category yields coarse granularity (each question shifts a category rate by `0.10`), and human spot-checking covered `n = 8` questions.
5. **Known `D11` HTML entity defect:** Some `D11` chunks contain `&gt;` instead of `>` (e.g., `&gt; 70 years`); left unedited to keep `data/` immutable during baseline evaluation.
6. **BM25 chunking baseline only:** The 7-configuration chunking comparison used BM25 as a lexical proxy rather than dense embeddings.
7. **Chunk size not re-tested with dense embeddings:** Dense retrieval was evaluated only on the single BM25-selected configuration (`u12_t200_o30`).

---

## 7. Future Work

- **Multi-document retrieval improvements:** Increase `K` (e.g., `K = 8–10`), add cross-encoder reranking or per-document diversification (MMR), and test hybrid BM25 + dense retrieval to lift Category D recall (`0.569` at `K = 5` vs. `0.747` at `K = 10`).
- **Chunk-size re-test & data cleanup:** Fix the `&gt;` entity in `D11` and re-benchmark chunk sizes (`100`–`360` words) using `models/gemini-embedding-001`.
- **Stronger evaluation hygiene:** Test a trap-blind system prompt, expand the question set beyond 40 items, and pair LLM judging with an expanded human audit targeting subtle classification/attribution errors like `Q32`.

---

## 8. How to Reproduce

1. **Environment:** Python 3.11+, install `google-genai`, `python-dotenv`, `numpy`, `matplotlib`. Place `GEMINI_API_KEY=...` in `.env` (never commit `.env`).
2. **API stages (cached outputs already in `results/`):**
   ```powershell
   python src/embed.py                    # embeds 187 chunks -> results/embeddings.json, results/vector_index.pkl
   python src/retrieve.py                 # top-10 retrieval -> results/retrieval_raw.json, results/retrieval_metrics.json
   python src/generate.py --mode full     # K=5 answers -> results/generations.jsonl
   ```
3. **Offline evaluation, attribution & report (0 API calls):**
   ```powershell
   python src/metrics_deterministic.py    # -> results/metrics_deterministic.json & .csv
   python src/summarize_generation.py     # -> results/generation_metrics.json & .csv
   python src/spot_check_agreement.py     # -> human vs judge agreement (n=8)
   python src/failure_attribution.py      # -> results/failure_attribution.json & .csv
   python src/make_report.py              # -> results/figures/*.png & results/REPORT.md
   ```

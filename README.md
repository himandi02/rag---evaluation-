# RAG System Evaluation: Public Nutrition Guidelines

An end-to-end **Retrieval-Augmented Generation (RAG)** system and evaluation benchmark built over 12 public salt/sodium and sugar intake guidelines, created as a Data Science Internship individual task.

In addition to standard **retrieval** and **generation** metrics across four question types (*answer exists*, *partially exists*, *does not exist*, and *conflicting information*), this project addresses the advanced diagnostic challenge: **attributing every failure to retrieval, generation, or both**.

> **Full Report:** [RAG_Evaluation_Report_Himandi_Weerasekara.pdf](results/RAG_Evaluation_Report_Himandi_Weerasekara.pdf) | [Markdown Report](results/REPORT.md)

---

## Headline Results

| Metric | Score | Notes |
| :--- | :---: | :--- |
| **MRR (Categories A/B/D)** | **0.944** | First relevant chunk typically at rank 1 (`P@1 = 0.900`, `Doc Hit@5 = 1.000`) |
| **Recall@5 / Recall@10** | **0.823 / 0.899** | A & B reach `0.950` at `K = 5`; Category D climbs from `0.569` to `0.747` at `K = 10` |
| **Faithfulness** | **1.000** | Every generated claim is grounded in the retrieved top-5 context (`n = 40`) |
| **Answer Correctness** | **0.838** | `27/40` scored `1.0`, `13/40` scored `0.5`, `0/40` scored `0.0` |
| **Hallucination Rate** | **0.000** *(present)* / **0.025** *(flag)* | `0/10` hallucinations on unanswerable traps; `1/40` flag on `Q37` |
| **Category C Abstention** | **100%** (`10/10`) | Cleanly abstained even when `8/10` prompts contained near-miss distractors |
| **Citation Validity** | **99.2%** (`129/130`) | Only 1 formatting slip (`[D07]` missing page number on `Q22`) |
| **Human Spot-Check (`n = 8`)** | **100%** (`8/8`) | Blind check matched the LLM judge on exact correctness and hallucination |
| **Failure Attribution (`13/40`)** | **76.9% Retrieval-Involved** | `5` pure `RETRIEVAL`, `5` `BOTH`, `3` pure `GENERATION`, `0` Category C |

---

## 1. Corpus & 40-Question Benchmark

* **Corpus (`12` public documents, ~28,500 cleaned words, `187` chunks):** Public daily salt/sodium and sugar guidance from WHO (`D06`, `D07`), UK NHS and PHE/SACN (`D01`–`D03`), US HHS/USDA 2025–2030 and superseded 2020–2025 (`D04`, `D05`, `D08`), Harvard Health (`D09`), archived CDC (`D10`), US National Academies / NASEM (`D11`), and AHA (`D12`).
* **Natural real-world traps:** Unit differences (`g` of salt vs. `mg` of sodium; `1 g salt = 400 mg sodium`), superseded editions (`2020–2025` vs. `2025–2030`), archived/secondary sources, and distinct reference definitions (Adequate Intake vs. CDRR vs. limits).
* **40-question test set** (`data/rag_test_set_40_questions.json`, `10` per category; 97/97 automated ground-truth checks passed):
  * **`A_Answer_exists` (`Q01`–`Q10`):** Direct factual lookup with unit and source attribution.
  * **`B_Partially_exists` (`Q11`–`Q20`):** Answer the covered part and explicitly state what is missing (including cross-document calculation in `Q14`).
  * **`C_Does_not_exist` (`Q21`–`Q30`):** Abstain (`"Not found in the documents."`); includes cross-organisation (`Q22`), outside-knowledge (`Q26`), and false-premise (`Q30`) traps.
  * **`D_Conflicting_info` (`Q31`–`Q40`):** Report each source's position separately with attribution and explain why they differ.

---

## 2. Pipeline Architecture

| Stage | Implementation |
| :--- | :--- |
| **Cleaning & Chunking** | Config `u12_t200_o30` (`src/chunk_corpus.py`): boilerplate/cookie banners removed, blocks `<12` words merged, packed to ~200 words (~30-word overlap), never crossing documents → `187` chunks (median `174` words). Embeds `text_with_header` (source, title, date, region, PDF page). |
| **Embeddings & Index** | `models/gemini-embedding-001` (`3072`-dim L2-normalised vectors, `RETRIEVAL_DOCUMENT` / `RETRIEVAL_QUERY`), exact cosine similarity (`src/embed.py` → `results/vector_index.pkl`). |
| **Retrieval** | Top-`K = 5` chunks passed to the generator; top-10 cached in `results/retrieval_raw.json` for `Recall@10` and recovery diagnostics (`src/retrieve.py`). |
| **Generator** | `models/gemini-3.5-flash` (`temperature = 0.0`, `seed = 42`, `K = 5`) with strict context-only grounding, `[doc_id, p.X]` citations, unit discipline, labelled cross-doc calculations, and abstention rules (`src/generate.py`). |
| **Evaluation** | Deterministic checks (`src/metrics_deterministic.py`) + structured claim-level LLM judge (`claude-sonnet-5.5 (via Antigravity)`, `0/40` parse failures, validated by `src/judge.py`) + blind human spot-check (`src/spot_check_agreement.py`, `n = 8`). |
| **Failure Attribution** | Attributes every failure (`correctness < 1` or hallucination flag) into `RETRIEVAL`, `GENERATION`, `BOTH`, or Category C (`DISTRACTOR_ACCEPTED` / `MODEL_MEMORY`) and checks top-10 recovery (`src/failure_attribution.py`). |

---

## 3. Evaluation Summary

### Retrieval Performance (Categories A, B, D; `n = 30`)

| Category | N | P@1 | P@5 | Recall@5 | Recall@10 | MRR | Doc Hit@5 | Doc Recall@5 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `A_Answer_exists` | 10 | 0.900 | 0.340 | 0.950 | 1.000 | 0.950 | 1.000 | 0.950 |
| `B_Partially_exists` | 10 | 1.000 | 0.400 | 0.950 | 0.950 | 1.000 | 1.000 | 0.950 |
| `D_Conflicting_info` | 10 | 0.800 | 0.600 | 0.569 | 0.747 | 0.883 | 1.000 | 0.615 |
| **Overall (A/B/D)** | **30** | **0.900** | **0.447** | **0.823** | **0.899** | **0.944** | **1.000** | **0.838** |

* Both lexical failure cases from the BM25 baseline (`Q16` caffeine, `Q19` WHO sweeteners) jumped to **rank 1** under dense embeddings.
* On Category C (`n = 10`, no gold pages), `near_miss_hit_rate@5 = 0.800` (mean distractor share `0.220`).

### Generation Performance (`n = 40`)

| Category | N | Faithfulness | Correctness | `Corr = 1` | Hal (`present`) | Hal (`flag`) | `behavior_ok` | CtxRel (`P@5`) | Citation Validity | Abstain (C) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `A_Answer_exists` | 10 | 1.000 | 0.950 | 9/10 | 0.000 | 0.000 | 1.000 | 0.340 | 1.000 | — |
| `B_Partially_exists` | 10 | 1.000 | 0.850 | 7/10 | 0.000 | 0.000 | 1.000 | 0.400 | 1.000 | — |
| `C_Does_not_exist` | 10 | 1.000 | 1.000 | 10/10 | 0.000 | 0.000 | 1.000 | — | 0.889 | 1.000 |
| `D_Conflicting_info` | 10 | 1.000 | 0.550 | 1/10 | 0.000 | 0.100 | 0.800 | 0.600 | 1.000 | — |
| **Overall** | **40** | **1.000** | **0.8375** | **27/40** | **0.000** | **0.025** | **0.950** | **0.447*** | **0.992** | — |

*\*Context Relevance (`Precision@5`) is averaged over answerable categories A/B/D (`n = 30`).*

![Retrieval and Generation Metrics by Category](results/figures/metrics_by_category.png)

---

## 4. Failure Attribution: Retrieval vs. Generation

| Category | Failed | `RETRIEVAL` | `GENERATION` | `BOTH` | Cat C (`Dist / Mem`) | Missing Rel. in Top 10 (`All / Some / None / NoMiss@5`) |
| :--- | ---: | ---: | ---: | ---: | :---: | :---: |
| `A_Answer_exists` | 1/10 | 0 | 1 | 0 | 0 / 0 | 0 / 0 / 0 / 1 |
| `B_Partially_exists` | 3/10 | 1 | 2 | 0 | 0 / 0 | 0 / 0 / 1 / 2 |
| `C_Does_not_exist` | 0/10 | 0 | 0 | 0 | 0 / 0 | 0 / 0 / 0 / 0 |
| `D_Conflicting_info` | 9/10 | 4 | 0 | 5 | 0 / 0 | 2 / 3 / 3 / 1 |
| **Overall** | **13/40** | **5** | **3** | **5** | **0 / 0** | **2 / 3 / 4 / 4** |

**Key Takeaways:**
1. **Retrieval is the primary bottleneck:** Involved in **10/13 (`76.9%`)** of failures, heavily concentrated in multi-document conflict questions (`D_Conflicting_info`: `9/10` failed).
2. **Evidence completeness caps correctness:** `0/9` questions with partial retrieval (`evidence_completeness_5 < 1.0`) scored `1.0`, versus `17/21` (`81.0%`) when retrieval was complete.
3. **Top-10 recovery & corpus skew:** Two long documents (`D03` and `D11`) account for `52.9%` of all chunks and can crowd out shorter sources (`D07`, `D12`) at `K = 5`. Of the 9 failures missing relevant pages at `K = 5`, **5** recover missing pages in ranks 6–10 (`Q34` and `Q35` fully; `Q31`, `Q39`, `Q40` partially).
4. **Manual audit still matters (`Q32`):** On `Q32`, the generator placed AHA's 1,500 mg cardiovascular goal under an *Adequate Intake* heading—a subtle classification error missed by the LLM judge, illustrating why human review remains essential.

![Failure Causes by Category](results/figures/failure_causes_by_category.png)

![Per-Question Diagnostic Matrix](results/figures/per_question_diagnostic_matrix.png)

---

## 5. Repository Structure

```text
rag-nutrition-eval/
├─ README.md                       Project overview & reproduction guide
├─ requirements.txt                Python dependencies
├─ .gitignore                      Excludes .env, cache, smoke tests & backups
├─ data/                           Read-only corpus, metadata & 40-question benchmark
│  ├─ chunks_u12_t200_o30.jsonl      187 indexed chunks (with source headers)
│  ├─ corpus_pages_clean.jsonl       98 cleaned PDF pages
│  ├─ doc_metadata.json              Metadata per doc_id (D01–D12)
│  ├─ rag_test_set_40_questions.json 40 verified test questions + gold pages
│  └─ raw_pdfs/                      12 public source PDFs
├─ src/                            Modular pipeline & evaluation scripts
│  ├─ check_api.py                   Validate GEMINI_API_KEY & list models
│  ├─ chunk_corpus.py                Document-aware chunking (u12_t200_o30)
│  ├─ embed.py                       Gemini embeddings + L2 cosine vector index
│  ├─ retrieve.py                    Top-10 retrieval & P@K / R@K / MRR / Doc metrics
│  ├─ generate.py                    Grounded K=5 answer generation (temp=0, seed=42)
│  ├─ metrics_deterministic.py       Offline context relevance, citations & abstention
│  ├─ judge.py                       LLM-as-a-judge schema, validator & scorer
│  ├─ make_judge_batch.py            Batch prompt export for offline/agent judging
│  ├─ add_agent_judgments.py         Validate & append structured batch judgments
│  ├─ summarize_generation.py        Aggregate generation & judge metrics
│  ├─ spot_check_agreement.py        Blind human vs. judge agreement (n=8)
│  ├─ failure_attribution.py         Retrieval vs. generation attribution + top-10 check
│  ├─ make_report.py                 Generate core figures & results/REPORT.md
│  └─ build_pdf.py                   Generate extra DS figures, PDF & DOCX reports
├─ results/                        Cached outputs, metrics, figures & final reports
│  ├─ RAG_Evaluation_Report_Himandi_Weerasekara.pdf
│  ├─ REPORT.md
│  ├─ CHANGELOG.md
│  ├─ figures/                       All 7 high-resolution evaluation figures
│  └─ *.json / *.jsonl / *.csv       Cached embeddings, retrieval, generations & metrics
└─ reference/                      Excel audit workbooks & BM25 baseline scripts
```

---

## 6. Setup & Reproduction

### Prerequisites
* Python `3.11+`
* Install dependencies:
  ```powershell
  pip install -r requirements.txt
  ```
* *(Only needed if re-running Gemini API stages)* Create a `.env` file in the project root:
  ```env
  GEMINI_API_KEY=your_google_ai_studio_key_here
  ```

### Run Offline Evaluation, Charts & Reports (0 API Calls)
All embeddings, retrieval outputs, generated answers, and judgments are already cached in `results/`:

```powershell
python src/metrics_deterministic.py    # -> results/metrics_deterministic.json & .csv
python src/summarize_generation.py     # -> results/generation_metrics.json & .csv
python src/spot_check_agreement.py     # -> human vs. judge agreement (n=8)
python src/failure_attribution.py      # -> results/failure_attribution.json & .csv
python src/make_report.py              # -> 3 core figures & results/REPORT.md
python src/build_pdf.py                # -> 4 extra DS figures & PDF/DOCX report
```

### Re-Run Full Pipeline From Scratch (Uses Gemini API)
```powershell
python src/check_api.py                # verify API key & embedding model
python src/embed.py --step full        # embed 187 chunks -> results/embeddings.json
python src/embed.py --step index       # build cosine index -> results/vector_index.pkl
python src/retrieve.py                 # top-10 retrieval -> results/retrieval_raw.json & metrics
python src/generate.py --mode full     # K=5 answers -> results/generations.jsonl
```

---

## 7. Limitations & Next Steps
* **Limitations:** Trap-aware generator prompt; LLM judge can miss subtle domain misclassifications (`Q32`); small test set (`n = 40`, human spot-check `n = 8`); dense embeddings evaluated only on the BM25-chosen chunk config (`u12_t200_o30`); minor `&gt;` HTML entity defect preserved in `D11` to keep `data/` immutable.
* **Next Steps:** Increase `K` (`8–10`) with Maximal Marginal Relevance (MMR) or per-document chunk caps to fix Category D crowding, test hybrid BM25 + dense retrieval, clean `D11` and re-benchmark chunk sizes with dense embeddings, and run a trap-blind prompt ablation.

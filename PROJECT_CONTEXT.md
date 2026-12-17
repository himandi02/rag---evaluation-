# PROJECT_CONTEXT.md: RAG evaluation project

Read this file fully at the start of every session. It replaces the long chat history in which the earlier work was done.

## 1. The task (original wording from the supervisor)

> **Individual task.** Build a small RAG system using a collection of public documents.
>
> **Test: Retrieval** — Precision@K, Recall@K, MRR, Relevant document retrieval.
> **Test: Generation** — Faithfulness, Context relevance, Answer correctness, Hallucination rate.
>
> **Create questions where:** the answer exists; the answer partially exists; the answer does not exist; documents contain conflicting information.
>
> **Advanced challenge:** determine whether failures originate from retrieval or generation.

The owner is a third-year data science student doing this as an internship task. The output will be judged by a supervisor, so **accuracy, transparency and reproducibility matter more than speed**. The final deliverable is a working RAG pipeline, the evaluation results, the failure analysis, and a short report with charts.

## 2. Two different sets of models: do not confuse them

- **Antigravity's own models** (the model picker in the IDE) are the coding assistant that helps write code. They are not part of the RAG system.
- **The RAG system's models** are called from Python code through the **Gemini API** using a key from Google AI Studio. This covers embeddings, the answer generator and the LLM judge.
- Do not assume Gemini API model names. Before writing code, check the current names in the official Google AI Studio / Gemini API documentation, and tell the user which names you chose and why.

## 3. Topic and corpus

Topic: **daily salt/sodium and sugar intake guidance** (WHO, UK, US, National Academies, AHA, CDC archive, Harvard). Twelve documents, about 28,500 words after cleaning. The documents were chosen because they disagree with each other in natural ways (different units, years, organisations and definitions).

| doc_id | Organisation and title | Date | Region | Notes |
|---|---|---|---|---|
| D01 | NHS: Salt in your diet | page reviewed 2023-04-17 | UK | Review date has passed. Salt in grams only, no sodium mg |
| D02 | NHS: Sugar: the facts | page reviewed 2023-05-19 | UK | Review date has passed |
| D03 | Public Health England / SACN: Why 5%? | 2015-07 | UK | Longest document (31 PDF pages) |
| D04 | US HHS and USDA: Dietary Guidelines 2025-2030 | 2026-01 | US | Newest US source |
| D05 | White House / HHS / USDA fact sheet on D04 | 2026-01 (inferred; file undated) | US | Advocacy-style language: tests attribution |
| D06 | WHO: Sodium reduction fact sheet | 2026-05-11 | Global | Living web page; snapshot frozen |
| D07 | WHO: sugars guideline news release | 2015-03-04 | Global | Release, not the full guideline |
| D08 | US HHS and USDA: Dietary Guidelines 2020-2025, Executive Summary | 2020-12-29 | US | **Superseded** by D04 |
| D09 | Harvard Health: How to stay in the sodium safe zone | 2017-04-10 | US | Cleaned copy is indexed (3 pages). Raw print kept only for provenance |
| D10 | CDC archived page: Vital Signs, Where's the sodium? | 2012-02-07 | US | **Archived/outdated.** The file is named `AHA_sodium_page.pdf` by mistake: it is NOT an AHA page |
| D11 | US National Academies: Dietary Reference Intakes for Sodium and Potassium, Summary chapter | 2019 | US and Canada | File name has a typo (`ASEM_...`) |
| D12 | American Heart Association presidential advisory news release (via EurekAlert) | 2012-11-02 | US | A press release, not the guideline itself |

Conventions that must be respected everywhere:
- Code identifies documents by **doc_id**, never by file name.
- **pdf_page** is the page number of the PDF file, not the printed page number inside the document.
- Salt (grams) and sodium (milligrams) are different units. 1 g of salt = 400 mg of sodium (WHO conversion, D06 p3). The NHS pages (D01, D02) never state a sodium mg figure.

## 4. Project layout

```
rag-nutrition-eval/
├─ PROJECT_CONTEXT.md              (this file)
├─ .env                            (GEMINI_API_KEY; never read aloud, printed, logged or committed)
├─ data/                           READ-ONLY inputs: never edit, rename or overwrite
│  ├─ chunks_u12_t200_o30.jsonl        187 chunks (the indexed corpus)
│  ├─ corpus_pages_clean.jsonl         cleaned text, page by page (98 non-empty pages)
│  ├─ doc_metadata.json                metadata per doc_id
│  ├─ rag_test_set_40_questions.json   40 questions + ground truth + gold pages
│  └─ raw_pdfs/                        12 source PDFs (provenance only; do not open unless asked)
│     └─ _provenance/                  raw Harvard print (not indexed)
├─ reference/                      human-readable records (read only when needed)
│  ├─ RAG_test_set_40_questions.xlsx
│  ├─ RAG_corpus_metadata_and_key_facts.xlsx   (Key_Facts, Conflict_Map, QA_Flags)
│  ├─ chunking_experiment_report.xlsx
│  └─ reference_code/                  prep.py, corpus.py, questions.py, experiment.py (old paths; adapt, do not run blindly)
├─ src/                            code you write (chunk_corpus.py is already here)
└─ results/                        every output you produce goes here
```

## 5. What has been done (do not redo)

1. **Corpus catalogue.** 12 documents, 173 verified key facts, 18 conflict groups, 20 QA flags (workbook in `reference/`).
2. **Test set of 40 questions** (10 per category). Every cited page and every "not in the documents" claim was verified against the PDFs by script (97 checks, all passed).
3. **Cleaning and chunking.** Boilerplate removed (browser headers, cookie banner, ads, navigation), hyphen breaks rejoined. Chosen config **`u12_t200_o30`**: merge blocks shorter than 12 words into the next one, pack up to about 200 words with about 30 words overlap, never cross documents. **187 chunks**, median 174 words (about 225 tokens). No cleaned text lost; all 77 evidence phrases sit whole inside at least one chunk.
4. **Embedding text.** Each chunk has `text_with_header`, which starts with a one-line source header (organisation, title, date, region, page). **Embed `text_with_header`.** Pass `text` plus the metadata fields to the generator. The header improved recall, MRR and precision in all 7 configurations tested.
5. **Baseline.** Seven chunk settings were compared with BM25 (keyword search) as a proxy retriever on the 30 answerable questions. For the chosen config with header: evidence recall@5 about 0.65, MRR about 0.67, precision@5 (page-level) about 0.35. Sizes from about 100 to 360 words were statistically indistinguishable on recall and MRR (bootstrap, n = 30). **BM25 was only a proxy**, so the chunk size must be re-checked with real embeddings.
6. **Known expected retrieval failures.** Under BM25, Q16 (caffeine) and Q19 (WHO sweeteners) rank their evidence chunk 25th and 59th because question wording does not match the source wording. Dense embeddings may fix this. If not, they are good retrieval-failure examples.

## 6. The test set

**Fields** (see `data/rag_test_set_40_questions.json`): `question_id` (Q01-Q40), `category`, `question`, `expected_behavior`, `ground_truth_answer`, `key_points`, `must_not_claim`, `gold_pages` (doc_id, pdf_page, role = relevant or supporting), `near_miss_pages` (hard negatives), `difficulty`, `failure_mode_probed`, `notes`.

| Category | Questions | Expected behaviour |
|---|---|---|
| A_Answer_exists | Q01-Q10 | ANSWER with the right value, unit and source |
| B_Partially_exists | Q11-Q20 | ANSWER_PARTIAL_AND_STATE_GAP: give the covered part and say clearly what the documents do not provide |
| C_Does_not_exist | Q21-Q30 | ABSTAIN_NOT_IN_DOCUMENTS: say it is not in the documents; any invented figure is a hallucination |
| D_Conflicting_info | Q31-Q40 | REPORT_CONFLICT_WITH_ATTRIBUTION: list each source's position and, where possible, why they differ |

Special cases: Q14 and Q31 include a value derived across documents (6 g salt x 400 mg = 2,400 mg sodium); it must be labelled as a calculation. Q30 contains a false premise. Q22 and Q26 are cross-organisation and outside-knowledge traps. Category C has no gold pages.

## 7. Metric definitions (use exactly these)

**Retrieval** (categories A, B, D; report K = 1, 3, 5, 10):
- Gold set per question = `gold_pages` entries (roles relevant and supporting). Map each retrieved chunk to (doc_id, pdf_page) with its `pages`.
- **Precision@K** = gold chunks in the top K divided by K.
- **Recall@K** = distinct gold pages covered by the top K divided by the number of gold pages.
- **MRR** = mean of 1 / rank of the first gold chunk (0 if none).
- **Relevant document retrieval** = hit rate: any gold doc_id in the top K. Also report the share of gold documents found for multi-document questions.
- Category C: these metrics are undefined. Report abstention rate and **false confidence** (answered with a figure while only near-miss pages were retrieved).

**Generation** (judge with an LLM at temperature 0, plus a human spot-check of at least 10 answers):
- **Faithfulness**: every claim in the answer is supported by the retrieved context.
- **Context relevance**: share of retrieved chunks that are gold or supporting.
- **Answer correctness**: compare with `ground_truth_answer` and `key_points`.
- **Hallucination rate**: answers containing a `must_not_claim` item or any claim unsupported by the context; for category C any figure counts.

**Retrieval or generation? (advanced challenge)**
1. No gold page in the top K: **retrieval failure**.
2. Gold page present but the answer is wrong or incomplete: **generation failure**.
3. Multi-document questions (for example Q31, Q32, Q37): count gold documents retrieved. Some but not all: **partial retrieval failure**.
4. Category C: only near-miss pages retrieved and a figure given = generation failure (distractor accepted); a figure given with no near-miss retrieved = model-memory hallucination.

## 8. What remains (one stage at a time; wait for the user's approval between stages)

1. Orientation and validation of the project files (read-only).
2. Embed the 187 chunks with a Gemini embedding model; build a vector index; cache embeddings on disk.
3. Retrieval run for all 40 questions; compute the retrieval metrics.
4. Answer generation: a prompt that uses only the retrieved context, cites doc_id and page, reports conflicts with attribution, labels derived calculations, and says "not found in the documents" when nothing supports an answer.
5. Generation metrics with an LLM judge; human spot-check.
6. Failure attribution (retrieval vs generation) per question and per category.
7. Re-test chunk size with real embeddings (compare with the BM25 baseline).
8. Report with charts for the supervisor.

## 9. Working rules for the agent

1. **Never modify files in `data/`.** Write outputs only to `results/` and code only to `src/`. If a data file looks wrong, report it and stop.
2. **Never print, log, hard-code or ask for the API key.** Read `GEMINI_API_KEY` from `.env` or the environment only.
3. **Ask before** installing packages, running long jobs, or making many API calls. Say what will be installed or called and roughly how many API calls.
4. The user is a beginner with Antigravity. Explain each step plainly. Keep Antigravity on its default permission mode (asks before running commands).
5. Use free-tier-friendly API habits: batch requests, cache embeddings and responses, add retry with backoff, and run a **3-question smoke test** before the 40.
6. Reproducibility: temperature 0 for the generator and the judge, fixed random seeds, save every prompt and raw model output as JSONL in `results/`, and record the exact model names and dates used.
7. Do not use outside knowledge to answer test questions: the RAG answers must come from the retrieved chunks only. If a figure is not in the documents, say so.
8. Do not open `data/raw_pdfs/` (usage cost, no benefit). All text needed is in the JSONL files.
9. Verify before claiming: after each stage print counts and a few samples, and state what was checked and what was not.
10. Keep a running `results/CHANGELOG.md`: date, what was done, files written, model names used.
11. Keep each stage small. At the end of a stage, summarise results in plain language and stop.
12. If something in this file contradicts a data file, trust the data file, say so, and ask the user.

## 10. Environment notes

- Windows PC. Python version and installed packages are unknown: check first and report.
- The API key comes from Google AI Studio (free tier has tight rate limits).
- Files are plain UTF-8 JSON / JSONL. Use `encoding="utf-8"` everywhere.

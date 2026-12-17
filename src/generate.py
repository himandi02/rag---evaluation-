#!/usr/bin/env python3
"""Grounded RAG answer generation pipeline (Stage 4 — Generation).

Uses top-5 retrieved chunks from results/retrieval_raw.json plus document
metadata from data/doc_metadata.json. Saves prompts and raw outputs as UTF-8
JSONL in results/.
"""

import argparse
from datetime import datetime, timezone
import json
import os
import random
import time
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types


PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENV_PATH = PROJECT_ROOT / ".env"
TEST_SET_PATH = PROJECT_ROOT / "data" / "rag_test_set_40_questions.json"
DOC_METADATA_PATH = PROJECT_ROOT / "data" / "doc_metadata.json"
RETRIEVAL_RAW_PATH = PROJECT_ROOT / "results" / "retrieval_raw.json"
RESULTS_DIR = PROJECT_ROOT / "results"
SMOKE_OUT_PATH = RESULTS_DIR / "generations_smoke.jsonl"
FULL_OUT_PATH = RESULTS_DIR / "generations.jsonl"

GENERATOR_MODEL = "models/gemini-3.5-flash"
TOP_K = 5
TEMPERATURE = 0.0
SEED = 42
DELAY_BETWEEN_CALLS_S = 4.5
MAX_RETRIES = 5

SMOKE_QUESTION_IDS = ["Q01", "Q21", "Q33"]

SYSTEM_PROMPT = """You are a strict, evidence-grounded nutrition guidelines assistant.
Answer the user's question using ONLY the retrieved document excerpts provided in the context.

Follow these rules strictly:
1. Context-only grounding: Do NOT use outside, prior, or general knowledge. Every figure, recommendation, and claim must come directly from the provided excerpts.
2. Citations: Cite every claim inline using [doc_id, p.X] (for multi-page chunks, cite the page range or pages listed, e.g., [D01, p.1] or [D03, p.4-5]).
3. Units: Keep grams of salt (g) and milligrams of sodium (mg) strictly separate. Never equate 1 g of salt with 1,000 mg of sodium, and never attribute a sodium (mg) figure to a source that only states salt (g).
4. Derived calculations: Only perform a conversion or calculation if the conversion factor is explicitly stated in the provided excerpts. Clearly label any calculated number as "Calculation (derived across documents)" and cite both the base-value source and the conversion-factor source. Never invent a daily limit by multiplying a per-meal limit.
5. Partial coverage: If the excerpts answer only part of the question, provide the covered part with citations and explicitly state what is not found in the documents.
6. Unanswerable questions & false premises: If the excerpts do not contain the requested information—or only mention a different organisation, age group, region, or edition than the one asked—state clearly: "Not found in the documents." Do not supply any unstated figure or claim. If the question rests on a false premise not supported by the excerpts, reject the premise and state it is not found in the documents.
7. Conflicting sources: If multiple sources disagree across organisations, regions, definitions, or editions (including superseded or archived documents), report each source's position separately with organisation, date/edition, unit, and [doc_id, p.X] citation, and explain why they differ if the excerpts show why. Do not collapse conflicting figures into a single universal answer.
8. Be concise, direct, and accurate."""


def _redact(text: str, secret: str | None) -> str:
    if secret and secret in text:
        return text.replace(secret, "[REDACTED]")
    return text


def _is_quota_or_transient_error(exc: Exception) -> bool:
    code = getattr(exc, "code", None)
    if code in (429, 500, 502, 503, 504):
        return True
    msg = str(exc).upper()
    markers = ("429", "RESOURCE_EXHAUSTED", "QUOTA", "RATE", "TOO MANY REQUESTS", "503", "UNAVAILABLE")
    return any(m in msg for m in markers)


def format_context(top_chunks: list[dict], doc_metadata: dict[str, dict]) -> str:
    """Format top-K retrieved chunks using raw text plus metadata fields."""
    blocks: list[str] = []
    for rank, chunk in enumerate(top_chunks, start=1):
        doc_id = chunk["doc_id"]
        meta = doc_metadata[doc_id]
        pages = chunk["pages"]
        page_str = str(pages[0]) if len(pages) == 1 else f"{pages[0]}-{pages[-1]}"

        status_flags: list[str] = []
        if meta.get("superseded"):
            status_flags.append("SUPERSEDED")
        if meta.get("archived"):
            status_flags.append("ARCHIVED/OUTDATED")
        status_str = ", ".join(status_flags) if status_flags else "active"

        block = (
            f"[Excerpt {rank} | doc_id: {doc_id} | pdf_page: {page_str} | chunk_id: {chunk['chunk_id']}]\n"
            f"Organisation: {meta['organisation']}\n"
            f"Title: {meta['title']}\n"
            f"Region: {meta['region']} | Date: {meta['doc_date']} | Type: {meta['doc_type']}\n"
            f"Authority: {meta['authority_tier']} | Status: {status_str}\n"
            f"Text:\n{chunk['text']}"
        )
        blocks.append(block)
    return "\n\n---\n\n".join(blocks)


def build_user_prompt(question: str, context_str: str) -> str:
    return (
        f"Retrieved document excerpts (top {TOP_K}):\n\n"
        f"{context_str}\n\n"
        f"Question: {question}\n\n"
        "Answer using ONLY the excerpts above, following all citation, unit, conflict, "
        "calculation, and abstention rules:"
    )


def _load_existing_ids(out_path: Path) -> set[str]:
    if not out_path.exists():
        return set()
    existing: set[str] = set()
    with open(out_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                existing.add(json.loads(line)["question_id"])
    return existing


def generate_for_questions(
    question_ids: list[str] | None,
    out_path: Path,
    overwrite: bool = False,
) -> list[dict]:
    """Run grounded answer generation for the selected questions and save JSONL."""
    load_dotenv(dotenv_path=ENV_PATH)
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key or not api_key.strip():
        raise RuntimeError(f"GEMINI_API_KEY is missing or empty in {ENV_PATH.name}")
    api_key = api_key.strip()

    with open(TEST_SET_PATH, "r", encoding="utf-8") as f:
        questions = json.load(f)["questions"]
    with open(DOC_METADATA_PATH, "r", encoding="utf-8") as f:
        doc_metadata = json.load(f)
    with open(RETRIEVAL_RAW_PATH, "r", encoding="utf-8") as f:
        retrieval_by_id = {r["question_id"]: r for r in json.load(f)}

    if question_ids is not None:
        id_set = set(question_ids)
        selected = [q for q in questions if q["question_id"] in id_set]
    else:
        selected = questions

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if overwrite and out_path.exists():
        out_path.unlink()
    done_ids = set() if overwrite else _load_existing_ids(out_path)

    client = genai.Client(api_key=api_key)
    gen_config = types.GenerateContentConfig(
        system_instruction=SYSTEM_PROMPT,
        temperature=TEMPERATURE,
        seed=SEED,
    )

    records_written: list[dict] = []
    api_calls = 0
    t0 = time.perf_counter()

    for idx, q in enumerate(selected, start=1):
        qid = q["question_id"]
        if qid in done_ids:
            print(f"Skipping {qid} (already cached in {out_path.name})")
            continue

        top_k_chunks = retrieval_by_id[qid]["top_10"][:TOP_K]
        context_str = format_context(top_k_chunks, doc_metadata)
        user_prompt = build_user_prompt(q["question"], context_str)

        response = None
        for attempt in range(MAX_RETRIES + 1):
            try:
                api_calls += 1
                response = client.models.generate_content(
                    model=GENERATOR_MODEL,
                    contents=user_prompt,
                    config=gen_config,
                )
                break
            except Exception as exc:
                safe_msg = _redact(str(exc), api_key)
                if attempt < MAX_RETRIES and _is_quota_or_transient_error(exc):
                    wait_s = (2 ** (attempt + 1)) + random.uniform(0.5, 1.5)
                    print(
                        f"  [Quota/transient error on {qid}; retry {attempt + 1}/{MAX_RETRIES} "
                        f"in {wait_s:.1f}s] {safe_msg}"
                    )
                    time.sleep(wait_s)
                else:
                    raise RuntimeError(
                        f"Generation failed on {qid} after {attempt} retries: {safe_msg}"
                    ) from None

        assert response is not None
        answer_text = (response.text or "").strip()

        finish_reason = None
        if response.candidates:
            fr = getattr(response.candidates[0], "finish_reason", None)
            finish_reason = str(fr) if fr is not None else None

        usage = getattr(response, "usage_metadata", None)
        usage_dict = {
            "prompt_token_count": getattr(usage, "prompt_token_count", None),
            "candidates_token_count": getattr(usage, "candidates_token_count", None),
            "total_token_count": getattr(usage, "total_token_count", None),
        }

        record = {
            "question_id": qid,
            "category": q["category"],
            "question": q["question"],
            "model_name": GENERATOR_MODEL,
            "temperature": TEMPERATURE,
            "seed": SEED,
            "k": TOP_K,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "retrieved_chunks": [
                {
                    "chunk_id": c["chunk_id"],
                    "doc_id": c["doc_id"],
                    "pages": c["pages"],
                    "score": c["score"],
                }
                for c in top_k_chunks
            ],
            "system_prompt": SYSTEM_PROMPT,
            "user_prompt": user_prompt,
            "answer": answer_text,
            "finish_reason": finish_reason,
            "usage_metadata": usage_dict,
        }

        with open(out_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        records_written.append(record)

        if idx % 5 == 0 or idx == len(selected):
            print(f"Progress: {idx}/{len(selected)} questions processed ({qid})")

        if idx < len(selected):
            time.sleep(DELAY_BETWEEN_CALLS_S)

    elapsed = time.perf_counter() - t0
    print(f"Saved generation output to: {out_path}")
    print(f"New questions generated: {len(records_written)} | API calls: {api_calls} | Time: {elapsed:.2f} s")
    return records_written


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 4 grounded answer generation")
    parser.add_argument(
        "--mode",
        choices=["smoke", "full"],
        default="smoke",
        help="Run 3-question smoke test (Q01, Q21, Q33) or full 40-question generation",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing output JSONL instead of resuming",
    )
    args = parser.parse_args()

    if args.mode == "smoke":
        records = generate_for_questions(SMOKE_QUESTION_IDS, SMOKE_OUT_PATH, overwrite=True)
        print("\n=== Smoke Test Sample Answers ===")
        for rec in records:
            print(f"\n--- {rec['question_id']} ({rec['category']}) ---")
            print(f"Q: {rec['question']}")
            print(f"A: {rec['answer']}")
    else:
        generate_for_questions(None, FULL_OUT_PATH, overwrite=args.overwrite)


if __name__ == "__main__":
    main()

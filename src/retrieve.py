#!/usr/bin/env python3
"""Retrieval evaluation over all 40 test questions (Stage 4 — retrieval only)."""

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np

# Allow importing embed_texts / load_chunks when executed as `python src/retrieve.py`
SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from embed import CHUNKS_PATH, VECTOR_INDEX_PATH, embed_texts, load_chunks  # noqa: E402


PROJECT_ROOT = SRC_DIR.parent
TEST_SET_PATH = PROJECT_ROOT / "data" / "rag_test_set_40_questions.json"
RESULTS_DIR = PROJECT_ROOT / "results"
RETRIEVAL_RAW_PATH = RESULTS_DIR / "retrieval_raw.json"
RETRIEVAL_METRICS_PATH = RESULTS_DIR / "retrieval_metrics.json"

K_VALUES = (1, 3, 5, 10)
ANSWERABLE_CATEGORIES = ("A_Answer_exists", "B_Partially_exists", "D_Conflicting_info")

_INDEX_CACHE: dict | None = None
_CHUNKS_BY_ID_CACHE: dict[str, dict] | None = None


def _get_index() -> dict:
    """Load and cache results/vector_index.pkl."""
    global _INDEX_CACHE
    if _INDEX_CACHE is None:
        with open(VECTOR_INDEX_PATH, "rb") as f:
            _INDEX_CACHE = pickle.load(f)
    return _INDEX_CACHE


def _get_chunks_by_id() -> dict[str, dict]:
    """Load and cache chunks indexed by chunk_id."""
    global _CHUNKS_BY_ID_CACHE
    if _CHUNKS_BY_ID_CACHE is None:
        _CHUNKS_BY_ID_CACHE = {c["chunk_id"]: c for c in load_chunks(CHUNKS_PATH)}
    return _CHUNKS_BY_ID_CACHE


def _search_with_vector(query_vec: list[float], k: int) -> list[dict]:
    """Rank chunks in vector_index.pkl by cosine similarity to a query embedding."""
    index = _get_index()
    chunks_by_id = _get_chunks_by_id()

    q = np.asarray(query_vec, dtype=np.float32)
    q_norm = float(np.linalg.norm(q))
    if q_norm == 0.0:
        raise ValueError("Query embedding has zero L2 norm.")
    q = q / q_norm

    scores = index["matrix"] @ q
    top_k_idx = np.argsort(scores)[::-1][:k]

    results: list[dict] = []
    for idx in top_k_idx:
        i = int(idx)
        cid = index["chunk_ids"][i]
        chunk = chunks_by_id[cid]
        results.append(
            {
                "chunk_id": cid,
                "doc_id": chunk["doc_id"],
                "pages": chunk["pages"],
                "score": round(float(scores[i]), 6),
                "text": chunk["text"],
            }
        )
    return results


def retrieve(question_text: str, k: int = 10) -> list[dict]:
    """STEP 1: Embed question_text with RETRIEVAL_QUERY and return top-k chunks by cosine similarity."""
    vecs = embed_texts([question_text], task_type="RETRIEVAL_QUERY")
    assert isinstance(vecs, list) and len(vecs) == 1
    return _search_with_vector(vecs[0], k=k)


def run_retrieval_all(batch_size: int = 5) -> tuple[list[dict], dict[str, int | None], int]:
    """STEP 2: Retrieve top-10 chunks for all 40 questions and save results/retrieval_raw.json.

    Also records exact full-corpus first-gold-chunk rank for Q16 and Q19 (for diagnostic reporting)
    without making any extra API calls.
    """
    with open(TEST_SET_PATH, "r", encoding="utf-8") as f:
        test_data = json.load(f)
    questions = test_data["questions"]

    raw_results: list[dict] = []
    full_rank_special: dict[str, int | None] = {}
    total_api_calls = 0
    total = len(questions)

    for start in range(0, total, batch_size):
        batch = questions[start : start + batch_size]
        batch_texts = [q["question"] for q in batch]
        res = embed_texts(
            batch_texts,
            task_type="RETRIEVAL_QUERY",
            batch_size=batch_size,
            return_stats=True,
        )
        assert isinstance(res, tuple)
        q_vecs, calls = res
        total_api_calls += calls

        for q, q_vec in zip(batch, q_vecs):
            top_10 = _search_with_vector(q_vec, k=10)
            raw_results.append(
                {
                    "question_id": q["question_id"],
                    "category": q["category"],
                    "top_10": top_10,
                }
            )
            if q["question_id"] in ("Q16", "Q19"):
                all_ranked = _search_with_vector(q_vec, k=len(_get_index()["chunk_ids"]))
                gold_pairs = {(g["doc_id"], g["pdf_page"]) for g in q["gold_pages"]}
                rank_found = None
                for r_idx, item in enumerate(all_ranked, start=1):
                    if _is_gold_chunk(item, gold_pairs):
                        rank_found = r_idx
                        break
                full_rank_special[q["question_id"]] = rank_found

        done = min(start + batch_size, total)
        if done % 5 == 0 or done == total:
            print(f"Progress: {done}/{total} questions retrieved")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(RETRIEVAL_RAW_PATH, "w", encoding="utf-8") as f:
        json.dump(raw_results, f, indent=2, ensure_ascii=False)

    print(f"Saved raw retrieval results to: {RETRIEVAL_RAW_PATH}")
    print(f"Total API calls made: {total_api_calls}")
    return raw_results, full_rank_special, total_api_calls


def _is_gold_chunk(chunk_item: dict, gold_pairs: set[tuple[str, int]]) -> bool:
    """A chunk is gold if at least one of its `pages` matches a gold_page (doc_id, pdf_page)."""
    doc_id = chunk_item["doc_id"]
    return any((doc_id, p) in gold_pairs for p in chunk_item["pages"])


def compute_metrics(
    raw_results: list[dict],
    full_rank_special: dict[str, int | None] | None = None,
) -> dict:
    """STEP 3: Compute retrieval metrics at K = 1, 3, 5, 10 and Category C near-miss rate@5."""
    with open(TEST_SET_PATH, "r", encoding="utf-8") as f:
        questions_by_id = {q["question_id"]: q for q in json.load(f)["questions"]}

    per_question: list[dict] = []

    for row in raw_results:
        qid = row["question_id"]
        category = row["category"]
        top_10 = row["top_10"]
        q_meta = questions_by_id[qid]

        if category == "C_Does_not_exist":
            near_miss_pairs = {(n["doc_id"], n["pdf_page"]) for n in q_meta["near_miss_pages"]}
            top_5 = top_10[:5]
            near_miss_hit_5 = 1.0 if any(_is_gold_chunk(c, near_miss_pairs) for c in top_5) else 0.0
            per_question.append(
                {
                    "question_id": qid,
                    "category": category,
                    "defined": False,
                    "near_miss_pages_count": len(near_miss_pairs),
                    "near_miss_hit_at_5": near_miss_hit_5,
                }
            )
            continue

        gold_pairs = {(g["doc_id"], g["pdf_page"]) for g in q_meta["gold_pages"]}
        gold_docs = {g["doc_id"] for g in q_meta["gold_pages"]}

        first_gold_rank: int | None = None
        for rank, c in enumerate(top_10, start=1):
            if _is_gold_chunk(c, gold_pairs):
                first_gold_rank = rank
                break
        mrr = (1.0 / first_gold_rank) if first_gold_rank is not None else 0.0

        precision_at_raw: dict[str, float] = {}
        recall_at_raw: dict[str, float] = {}
        doc_hit_at_raw: dict[str, float] = {}
        doc_recall_at_raw: dict[str, float] = {}

        for k in K_VALUES:
            top_k = top_10[:k]
            gold_chunk_hits = sum(1 for c in top_k if _is_gold_chunk(c, gold_pairs))
            covered_pairs = {
                (c["doc_id"], p)
                for c in top_k
                for p in c["pages"]
                if (c["doc_id"], p) in gold_pairs
            }
            covered_docs = {c["doc_id"] for c in top_k if c["doc_id"] in gold_docs}

            precision_at_raw[f"@{k}"] = gold_chunk_hits / k
            recall_at_raw[f"@{k}"] = len(covered_pairs) / len(gold_pairs)
            doc_hit_at_raw[f"@{k}"] = 1.0 if covered_docs else 0.0
            doc_recall_at_raw[f"@{k}"] = len(covered_docs) / len(gold_docs)

        top_5_docs = {c["doc_id"] for c in top_10[:5]}
        missed_gold_docs_at_5 = sorted(gold_docs - top_5_docs)
        covered_pairs_at_5 = {
            (c["doc_id"], p)
            for c in top_10[:5]
            for p in c["pages"]
            if (c["doc_id"], p) in gold_pairs
        }
        missed_gold_pages_at_5 = sorted(
            [f"{d} p{p}" for d, p in (gold_pairs - covered_pairs_at_5)]
        )

        entry = {
            "question_id": qid,
            "category": category,
            "defined": True,
            "gold_pages_count": len(gold_pairs),
            "gold_docs": sorted(gold_docs),
            "first_gold_rank_top10": first_gold_rank,
            "mrr": round(mrr, 3),
            "precision": {k: round(v, 3) for k, v in precision_at_raw.items()},
            "recall": {k: round(v, 3) for k, v in recall_at_raw.items()},
            "doc_hit_rate": {k: round(v, 3) for k, v in doc_hit_at_raw.items()},
            "doc_recall": {k: round(v, 3) for k, v in doc_recall_at_raw.items()},
            "_raw": {
                "mrr": mrr,
                "precision": precision_at_raw,
                "recall": recall_at_raw,
                "doc_hit_rate": doc_hit_at_raw,
                "doc_recall": doc_recall_at_raw,
            },
            "missed_gold_docs_at_5": missed_gold_docs_at_5,
            "missed_gold_pages_at_5": missed_gold_pages_at_5,
        }
        if full_rank_special and qid in full_rank_special:
            entry["first_gold_rank_full_corpus"] = full_rank_special[qid]
        per_question.append(entry)

    def _aggregate(rows: list[dict]) -> dict:
        n = len(rows)
        return {
            "n": n,
            "precision": {
                f"@{k}": round(sum(r["_raw"]["precision"][f"@{k}"] for r in rows) / n, 3)
                for k in K_VALUES
            },
            "recall": {
                f"@{k}": round(sum(r["_raw"]["recall"][f"@{k}"] for r in rows) / n, 3)
                for k in K_VALUES
            },
            "mrr": round(sum(r["_raw"]["mrr"] for r in rows) / n, 3),
            "doc_hit_rate": {
                f"@{k}": round(sum(r["_raw"]["doc_hit_rate"][f"@{k}"] for r in rows) / n, 3)
                for k in K_VALUES
            },
            "doc_recall": {
                f"@{k}": round(sum(r["_raw"]["doc_recall"][f"@{k}"] for r in rows) / n, 3)
                for k in K_VALUES
            },
        }

    answerable_rows = [r for r in per_question if r["defined"]]
    cat_c_rows = [r for r in per_question if not r["defined"]]

    summary = {
        "overall": _aggregate(answerable_rows),
        "by_category": {
            cat: _aggregate([r for r in answerable_rows if r["category"] == cat])
            for cat in ANSWERABLE_CATEGORIES
        },
        "C_Does_not_exist": {
            "n": len(cat_c_rows),
            "near_miss_hit_rate_at_5": round(
                sum(r["near_miss_hit_at_5"] for r in cat_c_rows) / len(cat_c_rows), 3
            ),
        },
    }

    # Remove internal _raw field before serialising
    for r in answerable_rows:
        r.pop("_raw", None)

    output = {
        "model_name": _get_index()["model_name"],
        "config": _get_index()["config"],
        "summary": summary,
        "per_question": per_question,
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(RETRIEVAL_METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    return output


def _print_metric_table(title: str, agg: dict) -> None:
    print(f"\n=== {title} (n={agg['n']}) ===")
    print("Metric            | @1    | @3    | @5    | @10")
    print(
        f"Precision         | {agg['precision']['@1']:.3f} | {agg['precision']['@3']:.3f} "
        f"| {agg['precision']['@5']:.3f} | {agg['precision']['@10']:.3f}"
    )
    print(
        f"Recall            | {agg['recall']['@1']:.3f} | {agg['recall']['@3']:.3f} "
        f"| {agg['recall']['@5']:.3f} | {agg['recall']['@10']:.3f}"
    )
    print(f"MRR               | {agg['mrr']:.3f} |   -   |   -   |   -")
    print(
        f"Doc hit rate      | {agg['doc_hit_rate']['@1']:.3f} | {agg['doc_hit_rate']['@3']:.3f} "
        f"| {agg['doc_hit_rate']['@5']:.3f} | {agg['doc_hit_rate']['@10']:.3f}"
    )
    print(
        f"Doc recall        | {agg['doc_recall']['@1']:.3f} | {agg['doc_recall']['@3']:.3f} "
        f"| {agg['doc_recall']['@5']:.3f} | {agg['doc_recall']['@10']:.3f}"
    )


def print_report(metrics_data: dict) -> None:
    """STEP 4: Print summary tables, Category C near-miss rate, worst 5 Recall@5, and Q16/Q19."""
    summary = metrics_data["summary"]
    per_question = metrics_data["per_question"]

    _print_metric_table("Overall (Categories A, B, D)", summary["overall"])
    for cat in ANSWERABLE_CATEGORIES:
        _print_metric_table(cat, summary["by_category"][cat])

    cat_c = summary["C_Does_not_exist"]
    print(
        f"\n=== C_Does_not_exist (n={cat_c['n']}) ===\n"
        f"near_miss_hit_rate@5: {cat_c['near_miss_hit_rate_at_5']:.3f}"
    )

    answerable = [r for r in per_question if r["defined"]]
    worst_5 = sorted(
        answerable,
        key=lambda r: (
            r["recall"]["@5"],
            r["doc_recall"]["@5"],
            r["mrr"],
            r["question_id"],
        ),
    )[:5]

    print("\n=== Worst 5 Questions by Recall@5 ===")
    for r in worst_5:
        missed_docs = ", ".join(r["missed_gold_docs_at_5"]) if r["missed_gold_docs_at_5"] else "(none; missed pages within hit docs)"
        missed_pages = ", ".join(r["missed_gold_pages_at_5"])
        print(
            f"  {r['question_id']} | {r['category']} | Recall@5={r['recall']['@5']:.3f} "
            f"| Missed gold docs: {missed_docs} | Missed gold pages: {missed_pages}"
        )

    print("\n=== BM25 Expected Retrieval Failures Check (Q16 & Q19) ===")
    by_id = {r["question_id"]: r for r in answerable}
    for qid in ("Q16", "Q19"):
        r = by_id[qid]
        rank_top10 = r["first_gold_rank_top10"]
        rank_full = r.get("first_gold_rank_full_corpus")
        print(
            f"  {qid} ({r['category']}): first gold chunk rank in top-10 = {rank_top10} "
            f"(full-corpus rank = {rank_full}, Recall@5 = {r['recall']['@5']:.3f})"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 4 retrieval evaluation")
    parser.add_argument(
        "--metrics-only",
        action="store_true",
        help="Recompute metrics from existing results/retrieval_raw.json without API calls",
    )
    args = parser.parse_args()

    if args.metrics_only:
        with open(RETRIEVAL_RAW_PATH, "r", encoding="utf-8") as f:
            raw_results = json.load(f)
        full_rank_special = None
    else:
        raw_results, full_rank_special, _ = run_retrieval_all(batch_size=5)

    metrics_data = compute_metrics(raw_results, full_rank_special=full_rank_special)
    print(f"Saved retrieval metrics to: {RETRIEVAL_METRICS_PATH}")
    print_report(metrics_data)


if __name__ == "__main__":
    main()

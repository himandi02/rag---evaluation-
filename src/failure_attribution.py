#!/usr/bin/env python3
"""Stage 6 — Failure attribution (Retrieval vs Generation, NO API calls).

Inputs (read-only):
  - results/judgments.jsonl
  - results/metrics_deterministic.json
  - results/retrieval_raw.json
  - data/rag_test_set_40_questions.json  (for relevant gold_pages & near_miss_pages)

Outputs:
  - results/failure_attribution.json
  - results/failure_attribution.csv
"""

import csv
import json
import re
from collections import Counter
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
JUDGMENTS_PATH = PROJECT_ROOT / "results" / "judgments.jsonl"
DETERMINISTIC_PATH = PROJECT_ROOT / "results" / "metrics_deterministic.json"
RETRIEVAL_RAW_PATH = PROJECT_ROOT / "results" / "retrieval_raw.json"
TEST_SET_PATH = PROJECT_ROOT / "data" / "rag_test_set_40_questions.json"

OUT_JSON_PATH = PROJECT_ROOT / "results" / "failure_attribution.json"
OUT_CSV_PATH = PROJECT_ROOT / "results" / "failure_attribution.csv"

CATEGORIES = (
    "A_Answer_exists",
    "B_Partially_exists",
    "C_Does_not_exist",
    "D_Conflicting_info",
)

GEN_HALLUCINATION_TYPES = {
    "misclassification",
    "misattribution",
    "premise_accepted",
}


def _fmt_page(doc_id: str, page: int) -> str:
    return f"{doc_id} p.{page}"


def _classify_category_c_failure(
    judgment: dict,
    top_5_chunks: list[dict],
    near_miss_pages: list[dict],
) -> tuple[str, str]:
    """Classify a Category C failure as DISTRACTOR_ACCEPTED or MODEL_MEMORY."""
    nm_pairs = {(n["doc_id"], n["pdf_page"]) for n in near_miss_pages}
    nm_chunks = [
        c for c in top_5_chunks if any((c["doc_id"], p) in nm_pairs for p in c["pages"])
    ]
    if not nm_chunks:
        return (
            "MODEL_MEMORY",
            "No near-miss chunks were in the top 5 shown to the generator.",
        )

    # Check if unsupported claims / hallucination detail share figures or salient tokens with near-miss chunks
    claim_texts = [
        c["claim"] for c in judgment.get("claims", []) if c.get("supported") != "yes"
    ]
    hal_detail = judgment.get("hallucination", {}).get("detail", "")
    probe_text = " ".join(claim_texts + ([hal_detail] if hal_detail and hal_detail.lower() != "none" else []))
    probe_nums = set(re.findall(r"\d+(?:\.\d+)?", probe_text.replace(",", "")))
    probe_words = {
        w for w in re.findall(r"[a-z]{4,}", probe_text.lower())
        if w not in {"none", "from", "with", "that", "this", "have", "were", "does", "documents", "found"}
    }

    nm_combined = " ".join(c.get("text", "") for c in nm_chunks)
    nm_nums = set(re.findall(r"\d+(?:\.\d+)?", nm_combined.replace(",", "")))
    nm_words = set(re.findall(r"[a-z]{4,}", nm_combined.lower()))

    matched_nums = sorted(probe_nums & nm_nums)
    matched_words = sorted(probe_words & nm_words)
    if matched_nums or len(matched_words) >= 2:
        return (
            "DISTRACTOR_ACCEPTED",
            f"Claim overlaps near-miss chunk(s) {[c['chunk_id'] for c in nm_chunks]} "
            f"(nums={matched_nums}, terms={matched_words[:5]}).",
        )
    return (
        "MODEL_MEMORY",
        "Unsupported claim content was not found in any of the 5 shown chunks.",
    )


def attribute_failures() -> dict:
    with open(JUDGMENTS_PATH, "r", encoding="utf-8") as f:
        judgments = [json.loads(line) for line in f if line.strip()]
    with open(DETERMINISTIC_PATH, "r", encoding="utf-8") as f:
        det_data = json.load(f)
    with open(RETRIEVAL_RAW_PATH, "r", encoding="utf-8") as f:
        ret_by_id = {r["question_id"]: r for r in json.load(f)}
    with open(TEST_SET_PATH, "r", encoding="utf-8") as f:
        q_by_id = {q["question_id"]: q for q in json.load(f)["questions"]}

    det_by_id = {r["question_id"]: r for r in det_data["per_question"]}
    judg_by_id = {r["question_id"]: r for r in judgments}

    if len(judg_by_id) != 40:
        raise ValueError(f"Expected 40 judgments, found {len(judg_by_id)}")

    failures: list[dict] = []

    for i in range(1, 41):
        qid = f"Q{i:02d}"
        j_rec = judg_by_id[qid]
        d_rec = det_by_id[qid]
        r_rec = ret_by_id[qid]
        q_meta = q_by_id[qid]

        j_obj = j_rec["judgment"]
        c_met = j_rec["computed_metrics"]
        cat = j_rec["category"]

        corr = c_met["correctness"]
        hal_present = bool(j_obj["hallucination"]["present"])
        hal_type = j_obj["hallucination"]["type"]
        hal_flag = bool(c_met["hallucination_flag"])
        is_failure = (corr < 1) or hal_present or hal_flag
        if not is_failure:
            continue

        top_10 = r_rec["top_10"]
        top_5 = top_10[:5]
        top_5_pages = {(c["doc_id"], p) for c in top_5 for p in c["pages"]}

        # Map each (doc_id, page) in top 10 to its earliest 1-based rank
        first_rank_in_top10: dict[tuple[str, int], int] = {}
        for rank_idx, chunk in enumerate(top_10, start=1):
            for pg in chunk["pages"]:
                key = (chunk["doc_id"], pg)
                if key not in first_rank_in_top10:
                    first_rank_in_top10[key] = rank_idx

        # Missing relevant gold pages (top 5 vs top 10)
        rel_gold_pairs = sorted(
            {(g["doc_id"], g["pdf_page"]) for g in q_meta["gold_pages"] if g["role"] == "relevant"}
        )
        missing_rel_top5 = [gp for gp in rel_gold_pairs if gp not in top_5_pages]
        found_in_6_10 = [
            f"{_fmt_page(d, p)} (rank {first_rank_in_top10[(d, p)]})"
            for d, p in missing_rel_top5
            if (d, p) in first_rank_in_top10
        ]
        absent_in_top10 = [
            _fmt_page(d, p) for d, p in missing_rel_top5 if (d, p) not in first_rank_in_top10
        ]

        if not missing_rel_top5:
            top10_status = "none_missing_in_top5"
            any_in_top10: bool | None = None
        elif found_in_6_10 and not absent_in_top10:
            top10_status = "all_in_top10"
            any_in_top10 = True
        elif found_in_6_10 and absent_in_top10:
            top10_status = "some_in_top10"
            any_in_top10 = True
        else:
            top10_status = "none_in_top10"
            any_in_top10 = False

        # Failure attribution logic
        kps = j_obj["key_points"]
        missed_or_wrong_kps = [kp for kp in kps if kp["in_answer"] != "yes"]
        ret_kps_no = [kp["key_point"] for kp in missed_or_wrong_kps if kp["in_context"] == "no"]
        ret_kps_partial = [
            kp["key_point"] for kp in missed_or_wrong_kps if kp["in_context"] == "partial"
        ]
        gen_kps_yes = [kp["key_point"] for kp in missed_or_wrong_kps if kp["in_context"] == "yes"]

        if cat == "C_Does_not_exist":
            attribution, attr_detail = _classify_category_c_failure(
                j_obj, top_5, q_meta.get("near_miss_pages", [])
            )
            has_ret = False
            has_gen = True
        else:
            has_ret = len(ret_kps_no) > 0
            has_gen = (len(gen_kps_yes) > 0) or (hal_type in GEN_HALLUCINATION_TYPES)

            # Fallback for partial-context-only miss (e.g. Q31 where key point is ic=partial, ia=partial)
            if not has_ret and not has_gen and ret_kps_partial:
                has_ret = True
                attr_detail = (
                    "Missed/partial key point had in_context=partial (missing part not in top-5 context)."
                )
            else:
                parts: list[str] = []
                if ret_kps_no:
                    parts.append(f"in_context=no ({len(ret_kps_no)} kp)")
                if gen_kps_yes:
                    parts.append(f"in_context=yes missed/partial ({len(gen_kps_yes)} kp)")
                if hal_type in GEN_HALLUCINATION_TYPES:
                    parts.append(f"hallucination_type={hal_type}")
                attr_detail = "; ".join(parts)

            if has_ret and has_gen:
                attribution = "BOTH"
            elif has_ret:
                attribution = "RETRIEVAL"
            elif has_gen:
                attribution = "GENERATION"
            else:
                attribution = "UNCLASSIFIED"

        failures.append(
            {
                "question_id": qid,
                "category": cat,
                "correctness": corr,
                "hallucination_present": hal_present,
                "hallucination_type": hal_type,
                "hallucination_flag": hal_flag,
                "must_not_claim_violations": j_obj["must_not_claim_violations"],
                "behavior_ok": bool(j_obj["behavior_ok"]),
                "attribution": attribution,
                "attribution_detail": attr_detail,
                "missed_kp_in_context_no": ret_kps_no,
                "missed_kp_in_context_partial": ret_kps_partial,
                "missed_kp_in_context_yes": gen_kps_yes,
                "evidence_completeness_5": d_rec["evidence_completeness_5"],
                "missing_relevant_pages_top5": [_fmt_page(d, p) for d, p in missing_rel_top5],
                "missing_relevant_found_in_top10": found_in_6_10,
                "missing_relevant_still_absent_top10": absent_in_top10,
                "missing_relevant_in_top10_status": top10_status,
                "any_missing_relevant_in_top10": any_in_top10,
                "correctness_reason": j_obj["correctness_reason"],
            }
        )

    # Aggregate counts by category and overall
    all_labels = ("RETRIEVAL", "GENERATION", "BOTH", "DISTRACTOR_ACCEPTED", "MODEL_MEMORY")
    summary_by_category: dict[str, dict] = {}
    for cat in CATEGORIES:
        cat_fails = [f for f in failures if f["category"] == cat]
        counts = Counter(f["attribution"] for f in cat_fails)
        top10_counts = Counter(f["missing_relevant_in_top10_status"] for f in cat_fails)
        summary_by_category[cat] = {
            "total_questions": 10,
            "failed_questions": len(cat_fails),
            "passed_questions": 10 - len(cat_fails),
            "counts": {lbl: counts.get(lbl, 0) for lbl in all_labels},
            "missing_relevant_in_top10": {
                "none_missing_in_top5": top10_counts.get("none_missing_in_top5", 0),
                "all_in_top10": top10_counts.get("all_in_top10", 0),
                "some_in_top10": top10_counts.get("some_in_top10", 0),
                "none_in_top10": top10_counts.get("none_in_top10", 0),
            },
        }

    overall_counts = Counter(f["attribution"] for f in failures)
    overall_top10 = Counter(f["missing_relevant_in_top10_status"] for f in failures)
    summary_overall = {
        "total_questions": 40,
        "failed_questions": len(failures),
        "passed_questions": 40 - len(failures),
        "counts": {lbl: overall_counts.get(lbl, 0) for lbl in all_labels},
        "missing_relevant_in_top10": {
            "none_missing_in_top5": overall_top10.get("none_missing_in_top5", 0),
            "all_in_top10": overall_top10.get("all_in_top10", 0),
            "some_in_top10": overall_top10.get("some_in_top10", 0),
            "none_in_top10": overall_top10.get("none_in_top10", 0),
        },
    }

    return {
        "rules": {
            "failure_condition": "correctness < 1 OR hallucination.present == true OR computed_metrics.hallucination_flag == true",
            "RETRIEVAL": "A missed/wrong key point has in_context == 'no' (or partial-context-only miss when no in_context=='no'/'yes' miss occurs).",
            "GENERATION": "A missed/wrong key point has in_context == 'yes', OR hallucination.type in {misclassification, misattribution, premise_accepted}.",
            "BOTH": "Both RETRIEVAL and GENERATION conditions occur.",
            "Category_C": "DISTRACTOR_ACCEPTED if unsupported claim comes from a near-miss chunk in top 5; MODEL_MEMORY if in none of top 5.",
        },
        "summary": {
            "overall": summary_overall,
            "by_category": summary_by_category,
        },
        "failures": failures,
    }


def save_outputs(result: dict) -> None:
    OUT_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    fieldnames = [
        "question_id",
        "category",
        "correctness",
        "hallucination_present",
        "hallucination_type",
        "hallucination_flag",
        "behavior_ok",
        "attribution",
        "attribution_detail",
        "missed_kp_in_context_no",
        "missed_kp_in_context_partial",
        "missed_kp_in_context_yes",
        "evidence_completeness_5",
        "missing_relevant_pages_top5",
        "missing_relevant_found_in_top10",
        "missing_relevant_still_absent_top10",
        "missing_relevant_in_top10_status",
        "any_missing_relevant_in_top10",
        "correctness_reason",
    ]

    with open(OUT_CSV_PATH, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in result["failures"]:
            writer.writerow(
                {
                    "question_id": row["question_id"],
                    "category": row["category"],
                    "correctness": row["correctness"],
                    "hallucination_present": row["hallucination_present"],
                    "hallucination_type": row["hallucination_type"],
                    "hallucination_flag": row["hallucination_flag"],
                    "behavior_ok": row["behavior_ok"],
                    "attribution": row["attribution"],
                    "attribution_detail": row["attribution_detail"],
                    "missed_kp_in_context_no": " | ".join(row["missed_kp_in_context_no"]),
                    "missed_kp_in_context_partial": " | ".join(row["missed_kp_in_context_partial"]),
                    "missed_kp_in_context_yes": " | ".join(row["missed_kp_in_context_yes"]),
                    "evidence_completeness_5": row["evidence_completeness_5"],
                    "missing_relevant_pages_top5": "; ".join(row["missing_relevant_pages_top5"]),
                    "missing_relevant_found_in_top10": "; ".join(row["missing_relevant_found_in_top10"]),
                    "missing_relevant_still_absent_top10": "; ".join(row["missing_relevant_still_absent_top10"]),
                    "missing_relevant_in_top10_status": row["missing_relevant_in_top10_status"],
                    "any_missing_relevant_in_top10": row["any_missing_relevant_in_top10"],
                    "correctness_reason": row["correctness_reason"],
                }
            )


def print_report(result: dict) -> None:
    print(f"Saved JSON: {OUT_JSON_PATH}")
    print(f"Saved CSV : {OUT_CSV_PATH}\n")

    print("=== Failure Attribution Counts by Category ===")
    header = (
        f"{'Category':<18} | {'Fail':>4} | {'RET':>3} | {'GEN':>3} | {'BOTH':>4} | "
        f"{'DIST_ACC':>8} | {'MOD_MEM':>7} | {'Top10(All/Some/None/NoMiss)'}"
    )
    print(header)
    print("-" * len(header))

    rows = [(cat, result["summary"]["by_category"][cat]) for cat in CATEGORIES] + [
        ("Overall", result["summary"]["overall"])
    ]
    for name, s in rows:
        c = s["counts"]
        t = s["missing_relevant_in_top10"]
        t_str = f"{t['all_in_top10']}/{t['some_in_top10']}/{t['none_in_top10']}/{t['none_missing_in_top5']}"
        print(
            f"{name:<18} | {s['failed_questions']:>4} | {c['RETRIEVAL']:>3} | "
            f"{c['GENERATION']:>3} | {c['BOTH']:>4} | {c['DISTRACTOR_ACCEPTED']:>8} | "
            f"{c['MODEL_MEMORY']:>7} | {t_str}"
        )

    print("\n=== Per-Question Failure Attribution (n = {}) ===".format(len(result["failures"])))
    q_hdr = (
        f"{'QID':<4} | {'Category':<18} | {'Corr':>4} | {'Attribution':<11} | "
        f"{'Missing Rel @5':<24} | {'Found in Top 6-10':<24} | {'Top10 Status'}"
    )
    print(q_hdr)
    print("-" * len(q_hdr))
    for f in result["failures"]:
        miss_str = ", ".join(f["missing_relevant_pages_top5"]) or "-"
        found_str = ", ".join(f["missing_relevant_found_in_top10"]) or "-"
        print(
            f"{f['question_id']:<4} | {f['category']:<18} | {f['correctness']:>4.1f} | "
            f"{f['attribution']:<11} | {miss_str:<24} | {found_str:<24} | "
            f"{f['missing_relevant_in_top10_status']}"
        )


def main() -> None:
    result = attribute_failures()
    save_outputs(result)
    print_report(result)


if __name__ == "__main__":
    main()

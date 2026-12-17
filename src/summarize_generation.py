#!/usr/bin/env python3
"""Stage 5.3 — Summarize RAG generation & judge evaluation metrics (NO API calls).

Inputs (read-only):
  - results/judgments.jsonl
  - results/metrics_deterministic.json

Outputs:
  - results/generation_metrics.json
  - results/generation_metrics.csv
"""

import csv
import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
JUDGMENTS_PATH = PROJECT_ROOT / "results" / "judgments.jsonl"
DETERMINISTIC_PATH = PROJECT_ROOT / "results" / "metrics_deterministic.json"
OUT_JSON_PATH = PROJECT_ROOT / "results" / "generation_metrics.json"
OUT_CSV_PATH = PROJECT_ROOT / "results" / "generation_metrics.csv"

CATEGORIES = (
    "A_Answer_exists",
    "B_Partially_exists",
    "C_Does_not_exist",
    "D_Conflicting_info",
)


def _round4(val: float | None) -> float | None:
    return round(val, 4) if val is not None else None


def load_inputs() -> tuple[list[dict], dict]:
    with open(JUDGMENTS_PATH, "r", encoding="utf-8") as f:
        judgments = [json.loads(line) for line in f if line.strip()]
    with open(DETERMINISTIC_PATH, "r", encoding="utf-8") as f:
        deterministic = json.load(f)
    return judgments, deterministic


def validate_and_merge(judgments: list[dict], deterministic: dict) -> list[dict]:
    expected_ids = {f"Q{i:02d}" for i in range(1, 41)}

    if len(judgments) != 40:
        raise ValueError(f"Expected 40 judgment records, found {len(judgments)}")

    judg_by_id: dict[str, dict] = {}
    for rec in judgments:
        qid = rec["question_id"]
        if qid in judg_by_id:
            raise ValueError(f"Duplicate question_id in judgments.jsonl: {qid}")
        if rec.get("parse_failed"):
            raise ValueError(f"Judgment record has parse_failed=True on {qid}")
        judg_by_id[qid] = rec

    missing = sorted(expected_ids - set(judg_by_id.keys()))
    if missing:
        raise ValueError(f"Missing question_ids in judgments.jsonl: {missing}")

    det_by_id = {r["question_id"]: r for r in deterministic["per_question"]}
    if set(det_by_id.keys()) != expected_ids:
        raise ValueError("metrics_deterministic.json does not cover Q01-Q40.")

    merged: list[dict] = []
    for i in range(1, 41):
        qid = f"Q{i:02d}"
        j_rec = judg_by_id[qid]
        d_rec = det_by_id[qid]
        if j_rec["category"] != d_rec["category"]:
            raise ValueError(
                f"Category mismatch on {qid}: {j_rec['category']} vs {d_rec['category']}"
            )

        cat = j_rec["category"]
        j_obj = j_rec["judgment"]
        c_met = j_rec["computed_metrics"]

        # Do not report numeric recall for Category C
        num_recall = (
            None
            if cat == "C_Does_not_exist"
            else d_rec["numeric_recall_heuristic"]["numeric_recall_heuristic"]
        )

        merged.append(
            {
                "question_id": qid,
                "category": cat,
                "judge_model": j_rec["judge_model"],
                "faithfulness": c_met["faithfulness"],
                "correctness": c_met["correctness"],
                "correctness_eq_1": c_met["correctness"] == 1,
                "correctness_reason": j_obj["correctness_reason"],
                "hallucination_present": bool(j_obj["hallucination"]["present"]),
                "hallucination_type": j_obj["hallucination"]["type"],
                "hallucination_flag": bool(c_met["hallucination_flag"]),
                "must_not_claim_violations": j_obj["must_not_claim_violations"],
                "behavior_ok": bool(j_obj["behavior_ok"]),
                "claims_total": c_met["claims_total"],
                "claims_yes": c_met["claims_yes"],
                "claims_partial": c_met["claims_partial"],
                "claims_no": c_met["claims_no"],
                "context_relevance_p5": d_rec["context_relevance_p5"],
                "distractor_share_5": d_rec["distractor_share_5"],
                "evidence_completeness_5": d_rec["evidence_completeness_5"],
                "evidence_completeness_label": d_rec["evidence_completeness_label"],
                "citations_valid": d_rec["citations"]["valid_citations"],
                "citations_total": d_rec["citations"]["total_citations"],
                "citations_invalid": d_rec["citations"]["invalid_citations"],
                "citation_validity_rate": d_rec["citations"]["citation_validity_rate"],
                "cat_c_abstained": d_rec["abstention"]["cat_c_abstained"],
                "numeric_recall_heuristic": num_recall,
            }
        )

    return merged


def summarise_group(
    group_name: str,
    rows: list[dict],
    det_group_summary: dict,
    is_category_c: bool = False,
) -> dict:
    n = len(rows)
    if n == 0:
        raise ValueError(f"Empty group: {group_name}")

    faith_mean = _round4(sum(r["faithfulness"] for r in rows) / n)
    corr_mean = _round4(sum(r["correctness"] for r in rows) / n)
    corr_eq_1_count = sum(1 for r in rows if r["correctness_eq_1"])
    corr_eq_1_rate = _round4(corr_eq_1_count / n)

    hal_present_count = sum(1 for r in rows if r["hallucination_present"])
    hal_present_rate = _round4(hal_present_count / n)

    hal_flag_count = sum(1 for r in rows if r["hallucination_flag"])
    hal_flag_rate = _round4(hal_flag_count / n)

    beh_ok_count = sum(1 for r in rows if r["behavior_ok"])
    beh_ok_rate = _round4(beh_ok_count / n)

    # Deterministic metrics pulled directly from metrics_deterministic.json
    ctx_rel_p5 = det_group_summary["mean_context_relevance_p5"]
    cit_info = det_group_summary["citations"]
    cit_valid = cit_info["valid"]
    cit_total = cit_info["total"]
    cit_invalid = cit_info["invalid"]
    cit_validity_rate = cit_info["micro_validity_rate"]

    # Abstention rate reported for Category C; numeric recall NEVER reported for Category C
    abstention_rate = det_group_summary["cat_c_abstention_rate"] if is_category_c else None
    numeric_recall_heuristic = (
        None if is_category_c else det_group_summary["mean_numeric_recall_heuristic"]
    )

    return {
        "group": group_name,
        "n": n,
        "faithfulness_mean": faith_mean,
        "correctness_mean": corr_mean,
        "correctness_eq_1_count": corr_eq_1_count,
        "correctness_eq_1_rate": corr_eq_1_rate,
        "hallucination_present_count": hal_present_count,
        "hallucination_rate_present": hal_present_rate,
        "hallucination_flag_count": hal_flag_count,
        "hallucination_rate_flag": hal_flag_rate,
        "behavior_ok_count": beh_ok_count,
        "behavior_ok_rate": beh_ok_rate,
        "context_relevance_p5": ctx_rel_p5,
        "citations_valid": cit_valid,
        "citations_total": cit_total,
        "citations_invalid": cit_invalid,
        "citation_validity_rate": cit_validity_rate,
        "abstention_rate": abstention_rate,
        "numeric_recall_heuristic": numeric_recall_heuristic,
    }


def build_summary(judgments: list[dict], deterministic: dict) -> dict:
    merged = validate_and_merge(judgments, deterministic)
    judge_models = sorted({r["judge_model"] for r in judgments})

    det_summary = deterministic["summary"]
    by_category: dict[str, dict] = {}
    for cat in CATEGORIES:
        cat_rows = [r for r in merged if r["category"] == cat]
        by_category[cat] = summarise_group(
            group_name=cat,
            rows=cat_rows,
            det_group_summary=det_summary["by_category"][cat],
            is_category_c=(cat == "C_Does_not_exist"),
        )

    overall = summarise_group(
        group_name="overall",
        rows=merged,
        det_group_summary=det_summary["overall"],
        is_category_c=False,
    )

    cat_c_summary = by_category["C_Does_not_exist"]
    category_c_focus = {
        "n": cat_c_summary["n"],
        "abstention_rate": cat_c_summary["abstention_rate"],
        "hallucination_rate_present": cat_c_summary["hallucination_rate_present"],
        "hallucination_rate_flag": cat_c_summary["hallucination_rate_flag"],
        "extra_content_beyond_abstention_count": det_summary["by_category"][
            "C_Does_not_exist"
        ]["cat_c_extra_content_flagged"],
        "distractor_share_5": det_summary["by_category"]["C_Does_not_exist"][
            "mean_distractor_share_5"
        ],
    }

    return {
        "generator_model": deterministic["generator_model"],
        "judge_models": judge_models,
        "k": deterministic["k"],
        "n_questions": len(merged),
        "parse_failed_count": sum(1 for r in judgments if r.get("parse_failed")),
        "notes": {
            "hallucination_rate_present": "Share of answers with judgment.hallucination.present == true.",
            "hallucination_rate_flag": "Share of answers with computed_metrics.hallucination_flag == true (present OR unsupported claim OR must_not_claim violation).",
            "context_relevance_p5": "Deterministic Precision@5 over gold_pages (A/B/D only; undefined for Category C).",
            "citation_validity_rate": "Deterministic micro citation validity (valid_citations / total_citations).",
            "numeric_recall_heuristic": "Deterministic number-token overlap heuristic for A/B/D only; omitted for Category C.",
        },
        "summary": {
            "overall": overall,
            "by_category": by_category,
            "category_c": category_c_focus,
        },
        "per_question": merged,
    }


def save_outputs(result: dict) -> None:
    OUT_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    csv_fields = [
        "group",
        "n",
        "faithfulness_mean",
        "correctness_mean",
        "correctness_eq_1_count",
        "correctness_eq_1_rate",
        "hallucination_present_count",
        "hallucination_rate_present",
        "hallucination_flag_count",
        "hallucination_rate_flag",
        "behavior_ok_count",
        "behavior_ok_rate",
        "context_relevance_p5",
        "citations_valid",
        "citations_total",
        "citation_validity_rate",
        "abstention_rate",
        "numeric_recall_heuristic",
    ]

    ordered_groups = [
        result["summary"]["by_category"][cat] for cat in CATEGORIES
    ] + [result["summary"]["overall"]]

    with open(OUT_CSV_PATH, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields)
        writer.writeheader()
        for row in ordered_groups:
            writer.writerow({k: row[k] for k in csv_fields})


def _fmt(val: float | None, decimals: int = 3) -> str:
    if val is None:
        return "  -  "
    return f"{val:.{decimals}f}"


def print_table(result: dict) -> None:
    by_cat = result["summary"]["by_category"]
    ov = result["summary"]["overall"]
    rows = [by_cat[cat] for cat in CATEGORIES] + [ov]

    print(
        f"Generator: {result['generator_model']} (K={result['k']}) | "
        f"Judge: {', '.join(result['judge_models'])} | "
        f"Questions: {result['n_questions']} (parse_failed={result['parse_failed_count']})\n"
    )

    header = (
        f"{'Group':<18} | {'N':>2} | {'Faith':>6} | {'Corr':>6} | {'Corr=1':>6} | "
        f"{'Hal(Pres)':>9} | {'Hal(Flag)':>9} | {'BehOK':>6} | {'CtxRel@5':>8} | "
        f"{'CitValid':>15} | {'Abstain':>7} | {'NumRec(h)':>9}"
    )
    print(header)
    print("-" * len(header))
    for r in rows:
        cit_cell = (
            f"{_fmt(r['citation_validity_rate'])} ({r['citations_valid']}/{r['citations_total']})"
        )
        label = "Overall" if r["group"] == "overall" else r["group"]
        print(
            f"{label:<18} | {r['n']:>2} | "
            f"{_fmt(r['faithfulness_mean']):>6} | "
            f"{_fmt(r['correctness_mean']):>6} | "
            f"{_fmt(r['correctness_eq_1_rate']):>6} | "
            f"{_fmt(r['hallucination_rate_present']):>9} | "
            f"{_fmt(r['hallucination_rate_flag']):>9} | "
            f"{_fmt(r['behavior_ok_rate']):>6} | "
            f"{_fmt(r['context_relevance_p5']):>8} | "
            f"{cit_cell:>15} | "
            f"{_fmt(r['abstention_rate']):>7} | "
            f"{_fmt(r['numeric_recall_heuristic']):>9}"
        )

    cat_c = result["summary"]["category_c"]
    print(
        "\nCategory C (C_Does_not_exist, n=10): "
        f"abstention_rate = {cat_c['abstention_rate']:.3f}, "
        f"hallucination_rate (judgment.hallucination.present) = {cat_c['hallucination_rate_present']:.3f}, "
        f"hallucination_rate (computed_metrics.hallucination_flag) = {cat_c['hallucination_rate_flag']:.3f}."
    )


def main() -> None:
    judgments, deterministic = load_inputs()
    result = build_summary(judgments, deterministic)
    save_outputs(result)
    print(f"Saved JSON: {OUT_JSON_PATH}")
    print(f"Saved CSV : {OUT_CSV_PATH}\n")
    print_table(result)


if __name__ == "__main__":
    main()

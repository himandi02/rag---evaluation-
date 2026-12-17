#!/usr/bin/env python3
"""Stage 5.4 — Human spot-check vs LLM judge agreement (NO API calls).

Inputs (read-only):
  - results/human_spot_check.csv
  - results/judgments.jsonl
"""

import csv
import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SPOT_CHECK_PATH = PROJECT_ROOT / "results" / "human_spot_check.csv"
JUDGMENTS_PATH = PROJECT_ROOT / "results" / "judgments.jsonl"


def parse_human_correctness(raw: str, qid: str) -> float:
    text = raw.strip()
    if not text:
        raise ValueError(f"Missing human_correctness for {qid}")
    val = float(text)
    if val not in (0.0, 0.5, 1.0):
        raise ValueError(f"Invalid human_correctness for {qid}: {raw!r} (expected 0, 0.5, or 1)")
    return val


def parse_human_hallucination(raw: str, qid: str) -> bool:
    text = raw.strip().lower()
    if text in ("yes", "true", "1"):
        return True
    if text in ("no", "false", "0"):
        return False
    raise ValueError(f"Invalid human_hallucination for {qid}: {raw!r} (expected yes/no)")


def main() -> None:
    with open(SPOT_CHECK_PATH, "r", encoding="utf-8-sig", newline="") as f:
        human_rows = list(csv.DictReader(f))

    if not human_rows:
        raise ValueError(f"No rows found in {SPOT_CHECK_PATH}")

    with open(JUDGMENTS_PATH, "r", encoding="utf-8") as f:
        judg_by_id = {
            rec["question_id"]: rec
            for rec in (json.loads(line) for line in f if line.strip())
        }

    n = len(human_rows)
    corr_bin_agree = 0
    corr_exact_agree = 0
    hal_present_agree = 0
    hal_flag_agree = 0
    disagreements: list[dict] = []

    print(f"Spot-check file : {SPOT_CHECK_PATH}")
    print(f"Judgments file  : {JUDGMENTS_PATH}")
    print(f"Questions checked: {n}\n")

    header = (
        f"{'QID':<4} | {'Category':<18} | {'HumCorr':>7} | {'JdgCorr':>7} | "
        f"{'1vNot1':>6} | {'HumHal':>6} | {'JdgPres':>7} | {'JdgFlag':>7} | {'HalAgr':>6}"
    )
    print(header)
    print("-" * len(header))

    for row in human_rows:
        qid = row["question_id"].strip()
        if qid not in judg_by_id:
            raise ValueError(f"question_id {qid} not found in {JUDGMENTS_PATH}")
        j_rec = judg_by_id[qid]
        if j_rec.get("parse_failed"):
            raise ValueError(f"Judgment parse_failed=True for {qid}")

        h_corr = parse_human_correctness(row["human_correctness"], qid)
        h_hal = parse_human_hallucination(row["human_hallucination"], qid)

        j_corr = float(j_rec["computed_metrics"]["correctness"])
        j_hal_present = bool(j_rec["judgment"]["hallucination"]["present"])
        j_hal_flag = bool(j_rec["computed_metrics"]["hallucination_flag"])

        h_corr_bin = h_corr == 1.0
        j_corr_bin = j_corr == 1.0

        c_bin_ok = h_corr_bin == j_corr_bin
        c_exact_ok = h_corr == j_corr
        h_pres_ok = h_hal == j_hal_present
        h_flag_ok = h_hal == j_hal_flag

        corr_bin_agree += int(c_bin_ok)
        corr_exact_agree += int(c_exact_ok)
        hal_present_agree += int(h_pres_ok)
        hal_flag_agree += int(h_flag_ok)

        print(
            f"{qid:<4} | {row['category']:<18} | {h_corr:>7.1f} | {j_corr:>7.1f} | "
            f"{'YES' if c_bin_ok else 'NO':>6} | {'yes' if h_hal else 'no':>6} | "
            f"{'yes' if j_hal_present else 'no':>7} | {'yes' if j_hal_flag else 'no':>7} | "
            f"{'YES' if (h_pres_ok and h_flag_ok) else 'NO':>6}"
        )

        if not (c_bin_ok and h_pres_ok and h_flag_ok):
            disagreements.append(
                {
                    "question_id": qid,
                    "category": row["category"],
                    "human_correctness": h_corr,
                    "judge_correctness": j_corr,
                    "correctness_1_vs_not1_agree": c_bin_ok,
                    "human_hallucination": h_hal,
                    "judge_hallucination_present": j_hal_present,
                    "judge_hallucination_flag": j_hal_flag,
                    "human_notes": row["human_notes"].strip(),
                    "judge_reason": j_rec["judgment"]["correctness_reason"],
                }
            )

    print("\n=== Percent Agreement ===")
    print(
        f"Correctness (1 vs not 1)                        : "
        f"{100.0 * corr_bin_agree / n:.1f}% ({corr_bin_agree}/{n})"
    )
    print(
        f"Correctness (exact 0 / 0.5 / 1)                 : "
        f"{100.0 * corr_exact_agree / n:.1f}% ({corr_exact_agree}/{n})"
    )
    print(
        f"Hallucination (vs judgment.hallucination.present): "
        f"{100.0 * hal_present_agree / n:.1f}% ({hal_present_agree}/{n})"
    )
    print(
        f"Hallucination (vs computed_metrics.hallucination_flag): "
        f"{100.0 * hal_flag_agree / n:.1f}% ({hal_flag_agree}/{n})"
    )

    print("\n=== Disagreements ===")
    if not disagreements:
        print("None (0 disagreements).")
    else:
        for d in disagreements:
            print(
                f"- {d['question_id']} ({d['category']}): "
                f"correctness human={d['human_correctness']} vs judge={d['judge_correctness']} | "
                f"hallucination human={d['human_hallucination']} vs "
                f"judge_present={d['judge_hallucination_present']} / judge_flag={d['judge_hallucination_flag']}"
            )
            print(f"    human_notes : {d['human_notes']}")
            print(f"    judge_reason: {d['judge_reason']}")


if __name__ == "__main__":
    main()

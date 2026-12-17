#!/usr/bin/env python3
"""Append agent-written judgments to results/judgments.jsonl (NO API calls).

Usage:
    python src/add_agent_judgments.py results/agent_judge_batches/batch_01.json

Input file: a JSON list. Each item has `question_id` plus the judgment fields
(claims, key_points, must_not_claim_violations, hallucination, behavior_ok,
correctness, correctness_reason).

Each item is validated with judge.parse_and_validate_judgment (same rules and
schema as the API judge) and scored with judge.compute_scores_in_code.
Nothing is written unless EVERY item in the file validates.
"""

import argparse
from datetime import datetime, timezone
import json
import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from judge import (  # noqa: E402
    JUDGMENTS_PATH,
    TEST_SET_PATH,
    compute_scores_in_code,
    parse_and_validate_judgment,
)

AGENT_JUDGE_MODEL = "claude-sonnet-5.5 (via Antigravity)"
JUDGMENT_FIELDS = (
    "claims",
    "key_points",
    "must_not_claim_violations",
    "hallucination",
    "behavior_ok",
    "correctness",
    "correctness_reason",
)


def load_existing_records(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate and append agent judgments")
    parser.add_argument("batch_file", help="Path to a JSON list of judgments")
    args = parser.parse_args()

    with open(TEST_SET_PATH, "r", encoding="utf-8") as f:
        questions = {q["question_id"]: q for q in json.load(f)["questions"]}

    with open(args.batch_file, "r", encoding="utf-8") as f:
        items = json.load(f)
    if not isinstance(items, list):
        print("ERROR: batch file must contain a JSON list.")
        return 1

    existing = load_existing_records(JUDGMENTS_PATH)
    other_models = sorted({r["judge_model"] for r in existing if r["judge_model"] != AGENT_JUDGE_MODEL})
    if other_models:
        print(
            f"STOP: {JUDGMENTS_PATH.name} already has records from other judge model(s): {other_models}. "
            "Ask the project owner before appending."
        )
        return 2
    done_ids = {r["question_id"] for r in existing}

    new_records: list[dict] = []
    errors: list[str] = []
    seen_in_batch: set[str] = set()

    for item in items:
        qid = item.get("question_id") if isinstance(item, dict) else None
        if qid not in questions:
            errors.append(f"{qid!r}: unknown question_id")
            continue
        if qid in done_ids or qid in seen_in_batch:
            errors.append(f"{qid}: already judged (duplicate)")
            continue
        seen_in_batch.add(qid)
        q_meta = questions[qid]

        raw = {k: item[k] for k in JUDGMENT_FIELDS if k in item}
        try:
            judgment = parse_and_validate_judgment(
                json.dumps(raw), expected_key_points_count=len(q_meta["key_points"])
            )
            given = [kp["key_point"] for kp in judgment["key_points"]]
            if given != q_meta["key_points"]:
                raise ValueError("key_point strings/order differ from the test set")
            computed = compute_scores_in_code(judgment)
        except Exception as exc:
            errors.append(f"{qid}: {exc}")
            continue

        new_records.append(
            {
                "question_id": qid,
                "category": q_meta["category"],
                "judge_model": AGENT_JUDGE_MODEL,
                "temperature": None,
                "seed": None,
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "parse_failed": False,
                "judgment": judgment,
                "computed_metrics": computed,
                "usage_metadata": {},
            }
        )

    print(f"Items in file: {len(items)} | valid: {len(new_records)} | errors: {len(errors)}")
    for e in errors:
        print(f"  VALIDATION ERROR - {e}")
    if errors:
        print("Nothing saved (fix the batch file and re-run).")
        return 1

    JUDGMENTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(JUDGMENTS_PATH, "a", encoding="utf-8") as f:
        for rec in new_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    total = len(existing) + len(new_records)
    print(f"Saved {len(new_records)} records to {JUDGMENTS_PATH} (total now {total}/40).")
    for rec in new_records:
        m = rec["computed_metrics"]
        print(
            f"  {rec['question_id']}: faith={m['faithfulness']:.3f} corr={m['correctness']} "
            f"hal={m['hallucination_flag']} behavior_ok={rec['judgment']['behavior_ok']}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())


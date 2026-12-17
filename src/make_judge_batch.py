#!/usr/bin/env python3
"""Build a text batch of judge user prompts for specified question IDs (no API calls)."""

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.judge import build_judge_user_prompt, extract_excerpts_from_user_prompt

TEST_SET_PATH = PROJECT_ROOT / "data" / "rag_test_set_40_questions.json"
GENERATIONS_PATH = PROJECT_ROOT / "results" / "generations.jsonl"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Write judge input prompts for selected question IDs."
    )
    parser.add_argument(
        "--ids",
        nargs="+",
        required=True,
        help="Question IDs to include (e.g., Q01 Q22)",
    )
    parser.add_argument(
        "--out",
        required=True,
        help="Output file path (e.g., results/judge_inputs_batch0.txt)",
    )
    args = parser.parse_args()

    with open(TEST_SET_PATH, "r", encoding="utf-8") as f:
        questions_by_id = {
            q["question_id"]: q for q in json.load(f)["questions"]
        }

    with open(GENERATIONS_PATH, "r", encoding="utf-8") as f:
        gens_by_id = {
            row["question_id"]: row
            for line in f
            if line.strip()
            for row in (json.loads(line),)
        }

    blocks: list[str] = []
    for qid in args.ids:
        if qid not in questions_by_id:
            raise ValueError(f"Unknown question_id in test set: {qid}")
        if qid not in gens_by_id:
            raise ValueError(f"Missing generation for question_id: {qid}")
        q_meta = questions_by_id[qid]
        gen_row = gens_by_id[qid]
        excerpts_text = extract_excerpts_from_user_prompt(gen_row["user_prompt"])
        blocks.append(build_judge_user_prompt(q_meta, gen_row, excerpts_text))

    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = PROJECT_ROOT / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n=====\n".join(blocks) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()


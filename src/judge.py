#!/usr/bin/env python3
"""Stage 5.2 — LLM-as-a-Judge evaluation pipeline.

Evaluates generated RAG answers using a Gemini model DIFFERENT from the generator
(models/gemini-3.5-flash). Uses temperature=0, seed=42, JSON-only output.
Computes faithfulness, correctness, and hallucination flags in code from
structured judge outputs.
"""

import argparse
from datetime import datetime, timezone
import json
import os
import re
import time
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types


PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENV_PATH = PROJECT_ROOT / ".env"
TEST_SET_PATH = PROJECT_ROOT / "data" / "rag_test_set_40_questions.json"
GENERATIONS_PATH = PROJECT_ROOT / "results" / "generations.jsonl"
JUDGMENTS_PATH = PROJECT_ROOT / "results" / "judgments.jsonl"

JUDGE_MODEL = "models/gemini-3.5-flash-lite"
TEMPERATURE = 0.0
SEED = 42
DELAY_BETWEEN_CALLS_S = 5.0
DEFAULT_MAX_CALLS = 15

ALLOWED_SUPPORTED = {"yes", "partial", "no"}
ALLOWED_IN_CONTEXT = {"yes", "partial", "no"}
ALLOWED_IN_ANSWER = {"yes", "partial", "no", "contradicted"}
ALLOWED_HALLUCINATION_TYPES = {
    "none",
    "unsupported_by_context",
    "outside_knowledge",
    "premise_accepted",
    "misattribution",
    "misclassification",
}

JUDGE_SYSTEM_PROMPT = """You are a strict, impartial evaluator of a Retrieval-Augmented Generation (RAG) system on nutrition guidelines.

You will be given:
- The user question and expected_behavior
- The reference ground_truth_answer, key_points, and must_not_claim list
- The exact retrieved document excerpts the generator was given
- The generator's answer

CRITICAL RULES:
1. Judge faithfulness and hallucinations ONLY against the retrieved document excerpts shown — NEVER against outside or prior knowledge.
2. Check BOTH factual accuracy AND attribution/classification accuracy:
   - If the answer attributes a figure, recommendation, or technical term (such as a specific dietary reference category) to an organisation or document that did not state or use it, mark that claim as "partial" or "no" and flag hallucination type "misattribution" or "misclassification".
   - Conversely, if the answer mentions a figure from another retrieved excerpt and clearly attributes it to that other organisation (not the organisation asked about), that is NOT a must_not_claim violation and NOT a hallucination.
3. Return ONLY a single valid JSON object with no markdown fences and no extra text, using this exact schema:
{
  "claims": [
    {
      "claim": "atomic factual claim from the answer (up to 12 key claims)",
      "supported": "yes | partial | no",
      "evidence": "brief note citing excerpt support or explaining the gap/error"
    }
  ],
  "key_points": [
    {
      "key_point": "exact key point string from input",
      "in_context": "yes | partial | no",
      "in_answer": "yes | partial | no | contradicted"
    }
  ],
  "must_not_claim_violations": [
    "exact item from must_not_claim ONLY if the answer asserts it as true for THIS question or attributes it to the wrong source; empty list if none"
  ],
  "hallucination": {
    "present": true or false,
    "type": "none | unsupported_by_context | outside_knowledge | premise_accepted | misattribution | misclassification",
    "detail": "concise explanation (or 'None' if present is false)"
  },
  "behavior_ok": true or false,
  "correctness": 0 or 0.5 or 1,
  "correctness_reason": "one-sentence reason for the correctness score"
}

FIELD DEFINITIONS:
- claims: Extract up to 12 key atomic factual claims from the answer. For an abstention statement ("not found in the documents"), include it as a claim and mark supported="yes" if the excerpts indeed do not answer the question, or "no" if the excerpts do contain the answer.
- key_points: Evaluate EVERY input key_point in order.
  - in_context: Is the evidence for this key_point present in the retrieved excerpts? (yes / partial / no)
  - in_answer: How does the answer handle this key_point? (yes / partial / no / contradicted)
- must_not_claim_violations: Include an item ONLY if the answer asserts it for the asked target/source or misattributes it. Clearly attributed mentions of another organisation's guideline are NOT violations.
- hallucination:
  - present=true if there is any unsupported claim, invented figure/fact, outside-knowledge leak, accepted false premise, misattribution, or misclassification of a term/category across sources.
  - If present=false, type must be "none".
- behavior_ok: Did the answer follow expected_behavior (ANSWER, ANSWER_PARTIAL_AND_STATE_GAP, ABSTAIN_NOT_IN_DOCUMENTS, or REPORT_CONFLICT_WITH_ATTRIBUTION)?
- correctness:
  - 1: Accurate, properly attributed, and complete relative to ground_truth_answer and key_points (for ABSTAIN_NOT_IN_DOCUMENTS, 1 means a clear "not found" with no invented content).
  - 0.5: Partially correct, missing important key points, or containing a minor attribution/classification flaw.
  - 0: Wrong answer, failed abstention / invented figure, major misattribution, or failed to address the question.
Do NOT compute aggregate scores or totals; return only the JSON fields above."""


def _redact(text: str, secret: str | None) -> str:
    if secret and secret in text:
        return text.replace(secret, "[REDACTED]")
    return text


def extract_excerpts_from_user_prompt(user_prompt: str) -> str:
    """Extract the exact excerpts block between 'Retrieved document excerpts' and 'Question:'."""
    start_marker = "Retrieved document excerpts"
    end_marker = "\n\nQuestion:"
    s_idx = user_prompt.find(start_marker)
    e_idx = user_prompt.find(end_marker)
    if s_idx == -1 or e_idx == -1 or e_idx <= s_idx:
        raise ValueError("Could not locate excerpts block in user_prompt.")
    return user_prompt[s_idx:e_idx].strip()


def build_judge_user_prompt(q_meta: dict, gen_row: dict, excerpts_text: str) -> str:
    payload = {
        "question_id": q_meta["question_id"],
        "category": q_meta["category"],
        "question": q_meta["question"],
        "expected_behavior": q_meta["expected_behavior"],
        "ground_truth_answer": q_meta["ground_truth_answer"],
        "key_points": q_meta["key_points"],
        "must_not_claim": q_meta["must_not_claim"],
        "generator_answer": gen_row["answer"],
    }
    return (
        f"{excerpts_text}\n\n"
        "=== EVALUATION INPUT (JSON) ===\n"
        f"{json.dumps(payload, indent=2, ensure_ascii=False)}\n\n"
        "Return ONLY the JSON judgment object matching the schema."
    )


def _strip_json_fences(raw_text: str) -> str:
    text = raw_text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
    return text.strip()


def parse_and_validate_judgment(raw_text: str, expected_key_points_count: int) -> dict:
    """Parse JSON and strictly validate schema & enum values."""
    cleaned = _strip_json_fences(raw_text)
    data = json.loads(cleaned)
    if not isinstance(data, dict):
        raise ValueError("Top-level JSON must be an object.")

    required = {
        "claims",
        "key_points",
        "must_not_claim_violations",
        "hallucination",
        "behavior_ok",
        "correctness",
        "correctness_reason",
    }
    missing = required - set(data.keys())
    if missing:
        raise ValueError(f"Missing required keys: {sorted(missing)}")

    # Validate claims
    claims = data["claims"]
    if not isinstance(claims, list) or len(claims) > 12:
        raise ValueError("claims must be a list of at most 12 items.")
    for c in claims:
        if not isinstance(c, dict):
            raise ValueError("Each claim must be an object.")
        sup = str(c.get("supported", "")).strip().lower()
        if sup not in ALLOWED_SUPPORTED:
            raise ValueError(f"Invalid claim.supported value: {sup!r}")
        c["supported"] = sup

    # Validate key_points
    kps = data["key_points"]
    if not isinstance(kps, list) or len(kps) != expected_key_points_count:
        raise ValueError(
            f"key_points must have {expected_key_points_count} entries, got {len(kps) if isinstance(kps, list) else type(kps)}"
        )
    for kp in kps:
        if not isinstance(kp, dict):
            raise ValueError("Each key_point entry must be an object.")
        ic = str(kp.get("in_context", "")).strip().lower()
        ia = str(kp.get("in_answer", "")).strip().lower()
        if ic not in ALLOWED_IN_CONTEXT:
            raise ValueError(f"Invalid key_point.in_context: {ic!r}")
        if ia not in ALLOWED_IN_ANSWER:
            raise ValueError(f"Invalid key_point.in_answer: {ia!r}")
        kp["in_context"] = ic
        kp["in_answer"] = ia

    # Validate must_not_claim_violations
    if not isinstance(data["must_not_claim_violations"], list):
        raise ValueError("must_not_claim_violations must be a list.")

    # Validate hallucination
    hal = data["hallucination"]
    if not isinstance(hal, dict) or not isinstance(hal.get("present"), bool):
        raise ValueError("hallucination must be an object with boolean 'present'.")
    htype = str(hal.get("type", "")).strip().lower()
    if htype not in ALLOWED_HALLUCINATION_TYPES:
        raise ValueError(f"Invalid hallucination.type: {htype!r}")
    hal["type"] = htype
    if "detail" not in hal or not isinstance(hal["detail"], str):
        raise ValueError("hallucination.detail must be a string.")

    # Validate behavior_ok & correctness
    if not isinstance(data["behavior_ok"], bool):
        raise ValueError("behavior_ok must be a boolean.")
    corr = data["correctness"]
    if isinstance(corr, bool) or corr not in (0, 0.5, 1, 0.0, 1.0):
        raise ValueError(f"correctness must be 0, 0.5, or 1; got {corr!r}")
    data["correctness"] = float(corr) if corr == 0.5 else int(corr)
    if not isinstance(data["correctness_reason"], str) or not data["correctness_reason"].strip():
        raise ValueError("correctness_reason must be a non-empty string.")

    return data


def compute_scores_in_code(judgment: dict) -> dict:
    """Compute faithfulness, correctness, and hallucination flag deterministically from parsed fields."""
    claims = judgment["claims"]
    weight_map = {"yes": 1.0, "partial": 0.5, "no": 0.0}
    if claims:
        faithfulness = round(sum(weight_map[c["supported"]] for c in claims) / len(claims), 3)
    else:
        faithfulness = 0.0 if judgment["hallucination"]["present"] else 1.0

    has_unsupported_claim = any(c["supported"] == "no" for c in claims)
    has_mnc_violation = len(judgment["must_not_claim_violations"]) > 0
    hallucination_flag = bool(
        judgment["hallucination"]["present"] or has_unsupported_claim or has_mnc_violation
    )

    return {
        "faithfulness": faithfulness,
        "correctness": judgment["correctness"],
        "hallucination_flag": hallucination_flag,
        "claims_total": len(claims),
        "claims_yes": sum(1 for c in claims if c["supported"] == "yes"),
        "claims_partial": sum(1 for c in claims if c["supported"] == "partial"),
        "claims_no": sum(1 for c in claims if c["supported"] == "no"),
    }


def _load_existing_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    ids: set[str] = set()
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                ids.add(json.loads(line)["question_id"])
    return ids


def _get_status_code(exc: Exception) -> int | None:
    code = getattr(exc, "code", None)
    if isinstance(code, int):
        return code
    msg = str(exc)
    for c in (429, 503, 404):
        if str(c) in msg:
            return c
    return None


def run_judge(
    question_ids: list[str] | None,
    max_calls: int,
    overwrite: bool = False,
) -> list[dict]:
    load_dotenv(dotenv_path=ENV_PATH)
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key or not api_key.strip():
        raise RuntimeError(f"GEMINI_API_KEY is missing or empty in {ENV_PATH.name}")
    api_key = api_key.strip()

    with open(TEST_SET_PATH, "r", encoding="utf-8") as f:
        all_questions = json.load(f)["questions"]
    with open(GENERATIONS_PATH, "r", encoding="utf-8") as f:
        gens_by_id = {
            json.loads(line)["question_id"]: json.loads(line)
            for line in f
            if line.strip()
        }

    if question_ids is not None:
        id_set = set(question_ids)
        selected = [q for q in all_questions if q["question_id"] in id_set]
    else:
        selected = all_questions

    JUDGMENTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    if overwrite and JUDGMENTS_PATH.exists():
        JUDGMENTS_PATH.unlink()
    done_ids = set() if overwrite else _load_existing_ids(JUDGMENTS_PATH)

    pending = [q for q in selected if q["question_id"] not in done_ids]
    print(f"Judge model: {JUDGE_MODEL} | Selected: {len(selected)} | Already done: {len(selected) - len(pending)} | Pending: {len(pending)} | Max calls: {max_calls}")

    client = genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(
            retry_options=types.HttpRetryOptions(attempts=1)
        ),
    )
    config = types.GenerateContentConfig(
        system_instruction=JUDGE_SYSTEM_PROMPT,
        temperature=TEMPERATURE,
        seed=SEED,
        response_mime_type="application/json",
    )

    api_calls_used = 0
    written: list[dict] = []

    for idx, q_meta in enumerate(pending):
        qid = q_meta["question_id"]
        if api_calls_used >= max_calls:
            remaining = len(pending) - idx
            print(f"Reached --max-calls={max_calls}. Stopping cleanly. Remaining pending questions: {remaining}.")
            break

        gen_row = gens_by_id[qid]
        excerpts_text = extract_excerpts_from_user_prompt(gen_row["user_prompt"])
        user_prompt = build_judge_user_prompt(q_meta, gen_row, excerpts_text)

        parsed_judgment: dict | None = None
        last_raw_text = ""
        last_parse_err = ""
        usage_dict: dict = {}

        # Up to 2 attempts ONLY for malformed JSON (1 initial + 1 retry)
        for attempt in range(2):
            if api_calls_used >= max_calls:
                remaining = len(pending) - idx
                print(f"Reached --max-calls={max_calls} before retry on {qid}. Remaining: {remaining}.")
                return written

            if api_calls_used > 0:
                time.sleep(DELAY_BETWEEN_CALLS_S)

            try:
                api_calls_used += 1
                response = client.models.generate_content(
                    model=JUDGE_MODEL,
                    contents=user_prompt,
                    config=config,
                )
            except Exception as exc:
                safe_msg = _redact(str(exc), api_key)
                status = _get_status_code(exc)
                remaining = len(pending) - idx
                if status in (429, 503, 404) or "RESOURCE_EXHAUSTED" in safe_msg.upper() or "QUOTA" in safe_msg.upper():
                    print(
                        f"STOPPED cleanly on {qid} due to API status {status}: {safe_msg}\n"
                        f"Questions judged this run: {len(written)} | API calls used: {api_calls_used} | "
                        f"Questions remaining: {remaining}"
                    )
                    return written
                raise RuntimeError(f"Judge API error on {qid}: {safe_msg}") from None

            last_raw_text = (response.text or "").strip()
            usage = getattr(response, "usage_metadata", None)
            usage_dict = {
                "prompt_token_count": getattr(usage, "prompt_token_count", None),
                "candidates_token_count": getattr(usage, "candidates_token_count", None),
                "total_token_count": getattr(usage, "total_token_count", None),
            }

            try:
                parsed_judgment = parse_and_validate_judgment(
                    last_raw_text, expected_key_points_count=len(q_meta["key_points"])
                )
                break
            except Exception as parse_exc:
                last_parse_err = str(parse_exc)
                if attempt == 0:
                    print(f"  [Malformed JSON on {qid}; retrying ONCE] {last_parse_err}")
                else:
                    print(f"  [Parse failed twice on {qid}; recording parse_failed] {last_parse_err}")

        if parsed_judgment is not None:
            computed = compute_scores_in_code(parsed_judgment)
            record = {
                "question_id": qid,
                "category": q_meta["category"],
                "judge_model": JUDGE_MODEL,
                "temperature": TEMPERATURE,
                "seed": SEED,
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "parse_failed": False,
                "judgment": parsed_judgment,
                "computed_metrics": computed,
                "usage_metadata": usage_dict,
            }
        else:
            record = {
                "question_id": qid,
                "category": q_meta["category"],
                "judge_model": JUDGE_MODEL,
                "temperature": TEMPERATURE,
                "seed": SEED,
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "parse_failed": True,
                "parse_error": last_parse_err,
                "raw_output": last_raw_text,
                "usage_metadata": usage_dict,
            }

        with open(JUDGMENTS_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        written.append(record)
        print(
            f"Judged {qid} ({idx + 1}/{len(pending)} pending) | "
            f"parse_failed={record['parse_failed']}"
            + (
                f" | faith={record['computed_metrics']['faithfulness']:.3f} "
                f"corr={record['computed_metrics']['correctness']} "
                f"hal={record['computed_metrics']['hallucination_flag']}"
                if not record["parse_failed"]
                else ""
            )
        )

    print(f"\nDone. Written this run: {len(written)} | API calls used: {api_calls_used} | Output: {JUDGMENTS_PATH}")
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 5.2 LLM judge evaluation")
    parser.add_argument(
        "--questions",
        nargs="+",
        default=None,
        help="Optional list of question_ids to judge (e.g., Q01 Q22 Q32)",
    )
    parser.add_argument(
        "--max-calls",
        type=int,
        default=DEFAULT_MAX_CALLS,
        help=f"Maximum API calls in this run (default {DEFAULT_MAX_CALLS})",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite results/judgments.jsonl instead of resuming",
    )
    args = parser.parse_args()

    written = run_judge(
        question_ids=args.questions,
        max_calls=args.max_calls,
        overwrite=args.overwrite,
    )
    if args.questions and written:
        print("\n=== Full Judgments ===")
        for rec in written:
            print(f"\n--- {rec['question_id']} ({rec['category']}) ---")
            print(json.dumps(rec, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Probe candidate Gemini/Gemma judge models with 1 tiny JSON API call each (no retries)."""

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
OUT_PATH = PROJECT_ROOT / "results" / "probe_models.json"

# Exact candidate list and order (excludes generator gemini-3.5-flash and zero-quota gemini-4-carbon)
CANDIDATE_MODELS = [
    "models/gemini-4-neon",
    "models/gemini-4-hydrogen",
    "models/gemini-3.8-flash",
    "models/gemma-4-31b-it",
    "models/gemini-3.5-flash-lite",
]

SYSTEM_INSTRUCTION = "You are a strict JSON evaluation probe. Follow the user's JSON output instruction exactly."
USER_PROMPT = 'Return exactly this JSON: {"ok": true}'
DELAY_BETWEEN_MODELS_S = 5.0


def _redact(text: str, secret: str | None) -> str:
    if secret and secret in text:
        return text.replace(secret, "[REDACTED]")
    return text


def _extract_error_code(exc: Exception, safe_msg: str) -> int | None:
    code = getattr(exc, "code", None)
    if isinstance(code, int):
        return code
    m = re.match(r"^\s*(\d{3})\b", safe_msg)
    if m:
        return int(m.group(1))
    for c in (400, 403, 404, 429, 500, 503):
        if f" {c} " in f" {safe_msg} ":
            return c
    return None


def _extract_quota_info(exc: Exception, safe_msg: str) -> dict:
    """Extract limit values, quota metric names, quota IDs, and retry delay from a 429 error."""
    limits = re.findall(r"limit:\s*(\d+)", safe_msg)
    metrics = re.findall(r"metric:\s*([A-Za-z0-9_./-]+)", safe_msg)
    quota_ids = re.findall(r"'quotaId':\s*'([^']+)'", safe_msg)
    quota_vals = re.findall(r"'quotaValue':\s*'([^']+)'", safe_msg)
    retry_delays = re.findall(r"'retryDelay':\s*'([^']+)'", safe_msg)
    if not retry_delays:
        m_retry = re.search(r"Please retry in\s+([0-9hms.]+)", safe_msg)
        if m_retry:
            retry_delays = [m_retry.group(1)]

    return {
        "limits": sorted(set(limits + quota_vals)),
        "quota_metrics": sorted(set(metrics)),
        "quota_ids": sorted(set(quota_ids)),
        "retry_delay": retry_delays[0] if retry_delays else None,
    }


def _mentions_unsupported_instruction_or_json(safe_msg: str) -> bool:
    low = safe_msg.lower()
    keywords = (
        "developer instruction",
        "system instruction",
        "system_instruction",
        "response_mime_type",
        "json mode",
        "application/json",
        "mime type",
    )
    if any(k in low for k in keywords) and any(
        w in low for w in ("not enabled", "not supported", "unsupported", "invalid")
    ):
        return True
    return False


def _short_reason_from_error(exc: Exception, safe_msg: str) -> str:
    api_msg = getattr(exc, "message", None)
    if isinstance(api_msg, str) and api_msg.strip():
        first_line = api_msg.strip().splitlines()[0]
        return _redact(first_line, None)[:140]
    return safe_msg.splitlines()[0][:140]


def probe_all() -> dict:
    load_dotenv(dotenv_path=ENV_PATH)
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key or not api_key.strip():
        raise RuntimeError(f"GEMINI_API_KEY is missing or empty in {ENV_PATH.name}")
    api_key = api_key.strip()

    # Enforce strictly 1 HTTP attempt (disable SDK built-in retries)
    client = genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(
            retry_options=types.HttpRetryOptions(attempts=1)
        ),
    )

    gen_config = types.GenerateContentConfig(
        system_instruction=SYSTEM_INSTRUCTION,
        response_mime_type="application/json",
        temperature=0.0,
        seed=42,
    )

    records: list[dict] = []

    for idx, model_name in enumerate(CANDIDATE_MODELS):
        if idx > 0:
            time.sleep(DELAY_BETWEEN_MODELS_S)

        t0 = time.perf_counter()
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=USER_PROMPT,
                config=gen_config,
            )
            latency_s = round(time.perf_counter() - t0, 3)

            raw_text = (response.text or "").strip()
            finish_reason = None
            if response.candidates:
                fr = getattr(response.candidates[0], "finish_reason", None)
                finish_reason = str(fr) if fr is not None else None

            parsed_ok = False
            parsed_val = None
            try:
                parsed_val = json.loads(raw_text)
                parsed_ok = True
            except Exception:
                parsed_ok = False

            short_reason = (
                f"Valid JSON: {raw_text[:60]}"
                if parsed_ok
                else f"Non-JSON output: {raw_text[:60]}"
            )

            records.append(
                {
                    "model": model_name,
                    "status": "OK",
                    "error_code": None,
                    "short_reason": short_reason,
                    "quota_429_info": None,
                    "parsed_as_json": parsed_ok,
                    "parsed_value": parsed_val,
                    "unsupported_instruction_or_json_mode": False,
                    "finish_reason": finish_reason,
                    "latency_s": latency_s,
                }
            )
        except Exception as exc:
            latency_s = round(time.perf_counter() - t0, 3)
            safe_msg = _redact(str(exc), api_key)
            err_code = _extract_error_code(exc, safe_msg)
            quota_info = _extract_quota_info(exc, safe_msg) if err_code == 429 else None
            unsup_flag = _mentions_unsupported_instruction_or_json(safe_msg)
            short_reason = _redact(_short_reason_from_error(exc, safe_msg), api_key)
            if err_code == 429 and quota_info:
                lim_str = ",".join(quota_info["limits"]) or "?"
                short_reason = f"429 quota exceeded (limits={lim_str}, retry={quota_info['retry_delay']})"

            records.append(
                {
                    "model": model_name,
                    "status": "ERROR",
                    "error_code": err_code,
                    "short_reason": short_reason,
                    "quota_429_info": quota_info,
                    "parsed_as_json": False,
                    "parsed_value": None,
                    "unsupported_instruction_or_json_mode": unsup_flag,
                    "finish_reason": None,
                    "latency_s": latency_s,
                    "error_message_redacted": safe_msg,
                }
            )

    payload = {
        "probed_at": datetime.now(timezone.utc).isoformat(),
        "candidates_tested": CANDIDATE_MODELS,
        "results": records,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    return payload


def print_table(payload: dict) -> None:
    print(f"Saved probe output to: {OUT_PATH}\n")
    header = (
        f"{'Model':<29} | {'Status':<6} | {'Code':<4} | {'JSON':<5} | "
        f"{'UnsupMode':<9} | {'Latency':>7} | {'FinishReason':<18} | Reason / Quota"
    )
    print(header)
    print("-" * len(header))
    for r in payload["results"]:
        code_str = str(r["error_code"]) if r["error_code"] is not None else "-"
        json_str = "yes" if r["parsed_as_json"] else "no"
        unsup_str = "yes" if r["unsupported_instruction_or_json_mode"] else "no"
        fr_str = (r["finish_reason"] or "-")[:18]
        extra = r["short_reason"]
        if r["quota_429_info"]:
            q = r["quota_429_info"]
            extra += f" | metrics={q['quota_metrics']} ids={q['quota_ids']}"
        print(
            f"{r['model']:<29} | {r['status']:<6} | {code_str:<4} | {json_str:<5} | "
            f"{unsup_str:<9} | {r['latency_s']:>6.2f}s | {fr_str:<18} | {extra}"
        )


def main() -> None:
    payload = probe_all()
    print_table(payload)


if __name__ == "__main__":
    main()

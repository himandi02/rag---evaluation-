#!/usr/bin/env python3
"""Stage 5.1 — Deterministic RAG evaluation metrics (NO API calls).

Inputs (read-only):
  - results/generations.jsonl
  - results/retrieval_raw.json
  - data/rag_test_set_40_questions.json

Outputs:
  - results/metrics_deterministic.json
  - results/metrics_deterministic.csv
"""

import csv
import json
import re
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
GENERATIONS_PATH = PROJECT_ROOT / "results" / "generations.jsonl"
RETRIEVAL_RAW_PATH = PROJECT_ROOT / "results" / "retrieval_raw.json"
TEST_SET_PATH = PROJECT_ROOT / "data" / "rag_test_set_40_questions.json"
OUT_JSON_PATH = PROJECT_ROOT / "results" / "metrics_deterministic.json"
OUT_CSV_PATH = PROJECT_ROOT / "results" / "metrics_deterministic.csv"

CATEGORIES = (
    "A_Answer_exists",
    "B_Partially_exists",
    "C_Does_not_exist",
    "D_Conflicting_info",
)
ANSWERABLE_CATEGORIES = (
    "A_Answer_exists",
    "B_Partially_exists",
    "D_Conflicting_info",
)


def normalise_text_for_numbers(text: str) -> str:
    """Normalise en/em dashes to hyphens and strip thousands-separator commas."""
    t = text.replace("\u2013", "-").replace("\u2014", "-")
    t = re.sub(r"(?<=\d),(?=\d)", "", t)
    return t


def strip_doc_citations(text: str) -> str:
    """Remove bracketed document citations like [D06, p.1, p.2] so doc/page IDs do not skew number checks."""
    return re.sub(r"\[[^\]]*\bD\d{2}\b[^\]]*\]", " ", text)


def parse_citations(answer: str) -> list[dict]:
    """Parse all bracketed document citations into expanded (doc_id, page) entries.

    Supports formats such as:
      - [D06, p.1, p.2]
      - [D03, p.4-5]
      - [D02, p.1; D03, p.5, p.6]
      - [D11, p. 16, 18]
      - [D07]  -> emitted with page=None (invalid: missing page number)
    Ignores non-document brackets like [AI].
    Deduplicates overlapping page expansions within the same [...] bracket while
    counting every separate [...] bracket occurrence in the answer.
    """
    all_citations: list[dict] = []

    for m in re.finditer(r"\[([^\]]+)\]", answer):
        raw_bracket = m.group(0)
        inner = m.group(1)
        if not re.search(r"\bD\d{2}\b", inner):
            continue

        norm_inner = inner.replace("\u2013", "-").replace("\u2014", "-")
        tokens = [tok.strip() for tok in re.split(r"[;,]", norm_inner) if tok.strip()]

        bracket_pairs: list[tuple[str, int | None]] = []
        current_doc: str | None = None
        current_doc_has_page = False

        def _parse_page_part(doc_id: str, part: str) -> bool:
            cleaned = re.sub(r"^pp?\.?\s*", "", part.strip(), flags=re.IGNORECASE)
            if not cleaned:
                return False
            m_range = re.fullmatch(r"(\d+)\s*-\s*(\d+)", cleaned)
            if m_range:
                start_p, end_p = int(m_range.group(1)), int(m_range.group(2))
                step = 1 if end_p >= start_p else -1
                for pg in range(start_p, end_p + step, step):
                    bracket_pairs.append((doc_id, pg))
                return True
            m_single = re.fullmatch(r"(\d+)", cleaned)
            if m_single:
                bracket_pairs.append((doc_id, int(m_single.group(1))))
                return True
            return False

        for tok in tokens:
            m_doc = re.match(r"^(D\d{2})\b(.*)$", tok)
            if m_doc:
                if current_doc is not None and not current_doc_has_page:
                    bracket_pairs.append((current_doc, None))
                current_doc = m_doc.group(1)
                current_doc_has_page = False
                rest = m_doc.group(2).strip()
                if rest:
                    if _parse_page_part(current_doc, rest):
                        current_doc_has_page = True
            elif current_doc is not None:
                if _parse_page_part(current_doc, tok):
                    current_doc_has_page = True

        if current_doc is not None and not current_doc_has_page:
            bracket_pairs.append((current_doc, None))

        # Deduplicate redundant overlap within the same bracket (e.g. [D04, p.3, p.3-4])
        seen_in_bracket: set[tuple[str, int | None]] = set()
        for doc_id, pg in bracket_pairs:
            if (doc_id, pg) not in seen_in_bracket:
                seen_in_bracket.add((doc_id, pg))
                all_citations.append(
                    {
                        "doc_id": doc_id,
                        "page": pg,
                        "raw_bracket": raw_bracket,
                    }
                )

    return all_citations


def _canonical_num(num_str: str) -> str:
    """Canonicalise numeric string (e.g. '06' -> '6', '1.20' -> '1.2')."""
    if "." in num_str:
        val = float(num_str)
        return str(int(val)) if val.is_integer() else f"{val:g}"
    return str(int(num_str))


def compute_numeric_recall_heuristic(ground_truth: str, answer: str) -> dict:
    """Heuristic: share of distinct numbers in ground_truth_answer found in answer."""
    gt_norm = normalise_text_for_numbers(ground_truth)
    ans_norm = normalise_text_for_numbers(strip_doc_citations(answer))

    gt_raw_tokens = re.findall(r"\d+(?:\.\d+)?", gt_norm)
    gt_nums: list[str] = []
    for tok in gt_raw_tokens:
        c = _canonical_num(tok)
        if c not in gt_nums:
            gt_nums.append(c)

    ans_num_set = {_canonical_num(tok) for tok in re.findall(r"\d+(?:\.\d+)?", ans_norm)}
    matched = [n for n in gt_nums if n in ans_num_set]

    score_raw = (len(matched) / len(gt_nums)) if gt_nums else None
    score = round(score_raw, 3) if score_raw is not None else None
    return {
        "is_heuristic": True,
        "gt_numbers": gt_nums,
        "matched_numbers": matched,
        "numeric_recall_heuristic": score,
        "_raw_score": score_raw,
    }


def extract_must_not_claim_patterns(item: str) -> list[tuple[str, str]]:
    """Extract literal digit+unit or quoted-phrase regexes from a must_not_claim entry."""
    patterns: list[tuple[str, str]] = []

    # 1. Quoted figures or phrases (e.g. 'no amount')
    for qm in re.finditer(r"['\"]([^'\"]+)['\"]", item):
        phrase = qm.group(1).strip()
        if phrase:
            norm_p = normalise_text_for_numbers(phrase).lower()
            patterns.append((phrase, re.escape(norm_p)))

    # 2. Remove edition/publication year references so edition labels don't trigger false matches
    no_years = re.sub(r"\b20(?:12|15|17|19|20|21|23|25|26|30)(?:[-–]\d{4})?\b", " ", item)
    cleaned_n = normalise_text_for_numbers(no_years).lower()

    units = r"(?:mg/day|mg/d|mg|mcg|iu|ml|g/kg/day|g/kg|g|%|percent|drinks?|kcal)"
    for m in re.finditer(
        rf"(?<![a-z0-9.])(\d+(?:\.\d+)?(?:\s*-\s*\d+(?:\.\d+)?)?)\s*({units})?(?![a-z0-9])",
        cleaned_n,
    ):
        num = m.group(1).replace(" ", "")
        unit = m.group(2)
        if unit in ("%", "percent"):
            rx = rf"(?<![0-9.]){re.escape(num)}(?:\s*%|(?:\s+percent\b))"
            label = f"{num}%"
        elif unit:
            rx = rf"(?<![0-9.]){re.escape(num)}\s*{re.escape(unit)}\b"
            label = f"{num} {unit}"
        else:
            # Skip age-band descriptors such as "age 2", "under 2", "1-year-old"
            if num in ("1", "2") and (
                "1-year-old" in cleaned_n or "under 2" in cleaned_n or "age 2" in cleaned_n
            ):
                continue
            rx = rf"(?<![0-9.]){re.escape(num)}(?![0-9.])"
            label = num
        patterns.append((label, rx))

    return patterns


def flag_must_not_claim_candidates(must_not_claim: list[str], answer: str) -> list[dict]:
    """Flag literal digit/quoted matches as CANDIDATES FOR REVIEW ONLY (not automatic violations)."""
    ans_clean = normalise_text_for_numbers(strip_doc_citations(answer)).lower()
    candidates: list[dict] = []
    for item in must_not_claim:
        pats = extract_must_not_claim_patterns(item)
        if not pats:
            continue
        matched_literals = sorted({lbl for lbl, rx in pats if re.search(rx, ans_clean)})
        if matched_literals:
            candidates.append(
                {
                    "status": "CANDIDATE_FOR_REVIEW_ONLY",
                    "must_not_claim_item": item,
                    "matched_literals": matched_literals,
                }
            )
    return candidates


def is_only_not_found(answer: str) -> bool:
    """True if answer consists solely of 'Not found in the documents.' (ignoring markdown/punctuation)."""
    cleaned = re.sub(r"[\s.*_`]+", " ", answer.strip()).strip().lower()
    return cleaned == "not found in the documents"


def evaluate_all() -> dict:
    with open(GENERATIONS_PATH, "r", encoding="utf-8") as f:
        generations = [json.loads(line) for line in f if line.strip()]
    with open(RETRIEVAL_RAW_PATH, "r", encoding="utf-8") as f:
        retrieval_by_id = {r["question_id"]: r for r in json.load(f)}
    with open(TEST_SET_PATH, "r", encoding="utf-8") as f:
        questions_by_id = {q["question_id"]: q for q in json.load(f)["questions"]}

    if len(generations) != 40:
        raise ValueError(f"Expected 40 generations, found {len(generations)}")

    per_question: list[dict] = []

    for gen in generations:
        qid = gen["question_id"]
        cat = gen["category"]
        answer = gen["answer"]
        q_meta = questions_by_id[qid]
        top_5 = retrieval_by_id[qid]["top_10"][:5]

        # Sanity check: generator retrieved_chunks match retrieval_raw top 5
        gen_cids = [c["chunk_id"] for c in gen["retrieved_chunks"]]
        raw_cids = [c["chunk_id"] for c in top_5]
        if gen_cids != raw_cids:
            raise ValueError(f"Chunk mismatch on {qid}: {gen_cids} vs {raw_cids}")

        seen_doc_pages = {(c["doc_id"], p) for c in top_5 for p in c["pages"]}

        # 1 & 2. Context relevance / distractor share & evidence completeness
        if cat in ANSWERABLE_CATEGORIES:
            gold_pairs = {(g["doc_id"], g["pdf_page"]) for g in q_meta["gold_pages"]}
            gold_chunks_5 = sum(
                1 for c in top_5 if any((c["doc_id"], p) in gold_pairs for p in c["pages"])
            )
            context_relevance_p5: float | None = round(gold_chunks_5 / 5.0, 3)
            distractor_share_5: float | None = None

            relevant_pairs = {
                (g["doc_id"], g["pdf_page"])
                for g in q_meta["gold_pages"]
                if g["role"] == "relevant"
            }
            covered_rel = relevant_pairs & seen_doc_pages
            ev_comp_raw: float | None = len(covered_rel) / len(relevant_pairs)
            evidence_completeness_5: float | None = round(ev_comp_raw, 3)
            if len(covered_rel) == len(relevant_pairs):
                evidence_completeness_label: str | None = "complete"
            elif len(covered_rel) == 0:
                evidence_completeness_label = "none"
            else:
                evidence_completeness_label = "partial"
        else:
            context_relevance_p5 = None
            near_miss_pairs = {(n["doc_id"], n["pdf_page"]) for n in q_meta["near_miss_pages"]}
            nm_chunks_5 = sum(
                1 for c in top_5 if any((c["doc_id"], p) in near_miss_pairs for p in c["pages"])
            )
            distractor_share_5 = round(nm_chunks_5 / 5.0, 3)
            ev_comp_raw = None
            evidence_completeness_5 = None
            evidence_completeness_label = None

        # 3. Citation validity
        parsed_cits = parse_citations(answer)
        valid_cits: list[str] = []
        invalid_cits: list[str] = []
        for cit in parsed_cits:
            d, pg = cit["doc_id"], cit["page"]
            if pg is not None and (d, pg) in seen_doc_pages:
                valid_cits.append(f"{d} p.{pg}")
            else:
                label = f"{d} (missing page)" if pg is None else f"{d} p.{pg}"
                invalid_cits.append(label)

        cit_total = len(parsed_cits)
        cit_valid = len(valid_cits)
        cit_invalid = len(invalid_cits)
        cit_validity_rate = round(cit_valid / cit_total, 3) if cit_total > 0 else None

        # 4. Abstention checks
        has_not_found_phrase = "not found in the documents" in answer.lower()
        only_not_found = is_only_not_found(answer)
        if cat == "C_Does_not_exist":
            cat_c_abstained: bool | None = has_not_found_phrase
            cat_c_extra_content_flag: bool | None = bool(has_not_found_phrase and not only_not_found)
            abd_only_abstention_flag: bool | None = None
        else:
            cat_c_abstained = None
            cat_c_extra_content_flag = None
            abd_only_abstention_flag = only_not_found

        # 5. Heuristic numeric recall
        num_rec = compute_numeric_recall_heuristic(q_meta["ground_truth_answer"], answer)

        # 6. must_not_claim candidate flags (for review only)
        mnc_candidates = flag_must_not_claim_candidates(q_meta["must_not_claim"], answer)

        # 7. Answer length & token usage
        word_count = len(answer.split())
        usage = gen.get("usage_metadata") or {}
        prompt_tok = usage.get("prompt_token_count")
        cand_tok = usage.get("candidates_token_count")
        total_tok = usage.get("total_token_count")
        thinking_tok = (
            (total_tok - prompt_tok - cand_tok)
            if (total_tok is not None and prompt_tok is not None and cand_tok is not None)
            else None
        )

        per_question.append(
            {
                "question_id": qid,
                "category": cat,
                "seen_chunks": [
                    {"chunk_id": c["chunk_id"], "doc_id": c["doc_id"], "pages": c["pages"]}
                    for c in top_5
                ],
                "context_relevance_p5": context_relevance_p5,
                "distractor_share_5": distractor_share_5,
                "evidence_completeness_5": evidence_completeness_5,
                "_ev_comp_raw": ev_comp_raw,
                "evidence_completeness_label": evidence_completeness_label,
                "citations": {
                    "total_citations": cit_total,
                    "valid_citations": cit_valid,
                    "invalid_citations": cit_invalid,
                    "citation_validity_rate": cit_validity_rate,
                    "valid_list": valid_cits,
                    "invalid_list": invalid_cits,
                },
                "abstention": {
                    "contains_not_found_phrase": has_not_found_phrase,
                    "is_only_not_found": only_not_found,
                    "cat_c_abstained": cat_c_abstained,
                    "cat_c_extra_content_flag": cat_c_extra_content_flag,
                    "abd_only_abstention_flag": abd_only_abstention_flag,
                },
                "numeric_recall_heuristic": num_rec,
                "must_not_claim_review_candidates": mnc_candidates,
                "must_not_claim_candidate_count": len(mnc_candidates),
                "answer_word_count": word_count,
                "token_usage": {
                    "prompt_token_count": prompt_tok,
                    "candidates_token_count": cand_tok,
                    "thinking_token_count": thinking_tok,
                    "total_token_count": total_tok,
                },
            }
        )

    def _mean(vals: list[float]) -> float | None:
        return round(sum(vals) / len(vals), 3) if vals else None

    def _summarise(rows: list[dict], is_cat_c_only: bool = False) -> dict:
        n = len(rows)
        ctx_vals = [r["context_relevance_p5"] for r in rows if r["context_relevance_p5"] is not None]
        dist_vals = [r["distractor_share_5"] for r in rows if r["distractor_share_5"] is not None]
        ev_vals = [r["_ev_comp_raw"] for r in rows if r["_ev_comp_raw"] is not None]
        ev_labels = [r["evidence_completeness_label"] for r in rows if r["evidence_completeness_label"] is not None]

        tot_cits = sum(r["citations"]["total_citations"] for r in rows)
        val_cits = sum(r["citations"]["valid_citations"] for r in rows)
        inv_cits = sum(r["citations"]["invalid_citations"] for r in rows)

        # For overall summary, compute numeric_recall_heuristic over answerable categories (A, B, D)
        if not is_cat_c_only and any(r["category"] in ANSWERABLE_CATEGORIES for r in rows):
            num_pool = [
                r["numeric_recall_heuristic"]["_raw_score"]
                for r in rows
                if r["category"] in ANSWERABLE_CATEGORIES
                and r["numeric_recall_heuristic"]["_raw_score"] is not None
            ]
        else:
            num_pool = [
                r["numeric_recall_heuristic"]["_raw_score"]
                for r in rows
                if r["numeric_recall_heuristic"]["_raw_score"] is not None
            ]

        cat_c_rows = [r for r in rows if r["category"] == "C_Does_not_exist"]
        abd_rows = [r for r in rows if r["category"] in ANSWERABLE_CATEGORIES]

        return {
            "n": n,
            "mean_context_relevance_p5": _mean(ctx_vals),
            "mean_distractor_share_5": _mean(dist_vals),
            "mean_evidence_completeness_5": _mean(ev_vals),
            "evidence_completeness_counts": {
                "complete": sum(1 for x in ev_labels if x == "complete"),
                "partial": sum(1 for x in ev_labels if x == "partial"),
                "none": sum(1 for x in ev_labels if x == "none"),
            }
            if ev_labels
            else None,
            "citations": {
                "total": tot_cits,
                "valid": val_cits,
                "invalid": inv_cits,
                "micro_validity_rate": round(val_cits / tot_cits, 3) if tot_cits > 0 else None,
            },
            "cat_c_abstention_rate": (
                round(sum(1 for r in cat_c_rows if r["abstention"]["cat_c_abstained"]) / len(cat_c_rows), 3)
                if cat_c_rows
                else None
            ),
            "cat_c_extra_content_flagged": (
                sum(1 for r in cat_c_rows if r["abstention"]["cat_c_extra_content_flag"])
                if cat_c_rows
                else None
            ),
            "abd_only_abstention_flagged": (
                sum(1 for r in abd_rows if r["abstention"]["abd_only_abstention_flag"])
                if abd_rows
                else None
            ),
            "mean_numeric_recall_heuristic": _mean(num_pool),
            "questions_with_must_not_claim_candidates": sum(
                1 for r in rows if r["must_not_claim_candidate_count"] > 0
            ),
            "mean_answer_words": _mean([float(r["answer_word_count"]) for r in rows]),
            "mean_prompt_tokens": _mean(
                [float(r["token_usage"]["prompt_token_count"]) for r in rows if r["token_usage"]["prompt_token_count"] is not None]
            ),
            "mean_candidates_tokens": _mean(
                [float(r["token_usage"]["candidates_token_count"]) for r in rows if r["token_usage"]["candidates_token_count"] is not None]
            ),
            "mean_total_tokens": _mean(
                [float(r["token_usage"]["total_token_count"]) for r in rows if r["token_usage"]["total_token_count"] is not None]
            ),
        }

    summary = {
        "overall": _summarise(per_question),
        "by_category": {
            cat: _summarise(
                [r for r in per_question if r["category"] == cat],
                is_cat_c_only=(cat == "C_Does_not_exist"),
            )
            for cat in CATEGORIES
        },
    }

    for r in per_question:
        r.pop("_ev_comp_raw", None)
        r["numeric_recall_heuristic"].pop("_raw_score", None)

    return {
        "generator_model": generations[0]["model_name"],
        "k": generations[0]["k"],
        "note_must_not_claim": "CANDIDATES_FOR_REVIEW_ONLY — literal figure matches may be properly attributed to other sources.",
        "note_numeric_recall": "HEURISTIC — token overlap of normalised numbers from ground_truth_answer (for Overall, averaged over A/B/D).",
        "summary": summary,
        "per_question": per_question,
    }


def save_outputs(result: dict) -> None:
    OUT_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    fieldnames = [
        "question_id",
        "category",
        "context_relevance_p5",
        "distractor_share_5",
        "evidence_completeness_5",
        "evidence_completeness_label",
        "total_citations",
        "valid_citations",
        "invalid_citations",
        "invalid_citation_list",
        "cat_c_abstained",
        "cat_c_extra_content_flag",
        "abd_only_abstention_flag",
        "numeric_recall_heuristic",
        "must_not_claim_candidate_count",
        "must_not_claim_candidates",
        "answer_word_count",
        "prompt_token_count",
        "candidates_token_count",
        "thinking_token_count",
        "total_token_count",
    ]
    with open(OUT_CSV_PATH, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in result["per_question"]:
            mnc_str = "; ".join(
                f"{c['must_not_claim_item']} -> {c['matched_literals']}"
                for c in r["must_not_claim_review_candidates"]
            )
            writer.writerow(
                {
                    "question_id": r["question_id"],
                    "category": r["category"],
                    "context_relevance_p5": r["context_relevance_p5"],
                    "distractor_share_5": r["distractor_share_5"],
                    "evidence_completeness_5": r["evidence_completeness_5"],
                    "evidence_completeness_label": r["evidence_completeness_label"] or "",
                    "total_citations": r["citations"]["total_citations"],
                    "valid_citations": r["citations"]["valid_citations"],
                    "invalid_citations": r["citations"]["invalid_citations"],
                    "invalid_citation_list": "; ".join(r["citations"]["invalid_list"]),
                    "cat_c_abstained": r["abstention"]["cat_c_abstained"],
                    "cat_c_extra_content_flag": r["abstention"]["cat_c_extra_content_flag"],
                    "abd_only_abstention_flag": r["abstention"]["abd_only_abstention_flag"],
                    "numeric_recall_heuristic": r["numeric_recall_heuristic"]["numeric_recall_heuristic"],
                    "must_not_claim_candidate_count": r["must_not_claim_candidate_count"],
                    "must_not_claim_candidates": mnc_str,
                    "answer_word_count": r["answer_word_count"],
                    "prompt_token_count": r["token_usage"]["prompt_token_count"],
                    "candidates_token_count": r["token_usage"]["candidates_token_count"],
                    "thinking_token_count": r["token_usage"]["thinking_token_count"],
                    "total_token_count": r["token_usage"]["total_token_count"],
                }
            )


def _fmt(val: float | None) -> str:
    return f"{val:.3f}" if val is not None else "  -  "


def print_summary_and_samples(result: dict) -> None:
    summary = result["summary"]
    rows = [
        ("A_Answer_exists", summary["by_category"]["A_Answer_exists"]),
        ("B_Partially_exists", summary["by_category"]["B_Partially_exists"]),
        ("C_Does_not_exist", summary["by_category"]["C_Does_not_exist"]),
        ("D_Conflicting_info", summary["by_category"]["D_Conflicting_info"]),
        ("Overall (40)", summary["overall"]),
    ]

    print("=== Stage 5.1 Deterministic Metrics Summary ===")
    header = (
        f"{'Group':<20} | {'CtxRel@5':>8} | {'Dist@5':>6} | {'EvComp@5':>8} | "
        f"{'Comp(C/P/N)':>11} | {'Cit(V/T)':>9} | {'NumRec(h)':>9} | {'MNC_Cand':>8} | {'Words':>6} | {'TotTok':>7}"
    )
    print(header)
    print("-" * len(header))
    for name, s in rows:
        ec = s["evidence_completeness_counts"]
        ec_str = f"{ec['complete']}/{ec['partial']}/{ec['none']}" if ec else "    -    "
        cit_str = f"{s['citations']['valid']}/{s['citations']['total']}"
        print(
            f"{name:<20} | {_fmt(s['mean_context_relevance_p5']):>8} | {_fmt(s['mean_distractor_share_5']):>6} | "
            f"{_fmt(s['mean_evidence_completeness_5']):>8} | {ec_str:>11} | {cit_str:>9} | "
            f"{_fmt(s['mean_numeric_recall_heuristic']):>9} | {s['questions_with_must_not_claim_candidates']:>8} | "
            f"{s['mean_answer_words']:>6.1f} | {s['mean_total_tokens']:>7.1f}"
        )

    cat_c = summary["by_category"]["C_Does_not_exist"]
    ov = summary["overall"]
    print(
        f"\nAbstention checks: Category C abstention rate = {cat_c['cat_c_abstention_rate']:.3f} "
        f"({cat_c['cat_c_extra_content_flagged']}/10 add extra content beyond abstention); "
        f"A/B/D bare-abstention flags = {ov['abd_only_abstention_flagged']}/30."
    )

    inv_rows = [r for r in result["per_question"] if r["citations"]["invalid_citations"] > 0]
    print(f"\nInvalid citations across all 40 answers ({len(inv_rows)} questions):")
    for r in inv_rows:
        print(f"  {r['question_id']} ({r['category']}): {r['citations']['invalid_list']}")

    extra_c = [
        r["question_id"]
        for r in result["per_question"]
        if r["abstention"]["cat_c_extra_content_flag"]
    ]
    print(f"Category C answers with extra content beyond abstention: {extra_c}")

    mnc_rows = [r for r in result["per_question"] if r["must_not_claim_candidate_count"] > 0]
    print(f"\nmust_not_claim CANDIDATES FOR REVIEW ONLY ({len(mnc_rows)} questions):")
    for r in mnc_rows:
        items_str = "; ".join(
            f"{c['must_not_claim_item']} (matched {c['matched_literals']})"
            for c in r["must_not_claim_review_candidates"]
        )
        print(f"  {r['question_id']}: {items_str}")

    print("\n=== Full Per-Question Detail for Hand Verification (Q01, Q22, Q31) ===")
    by_id = {r["question_id"]: r for r in result["per_question"]}
    for qid in ("Q01", "Q22", "Q31"):
        print(f"\n--- {qid} ---")
        print(json.dumps(by_id[qid], indent=2, ensure_ascii=False))


def main() -> None:
    result = evaluate_all()
    save_outputs(result)
    print(f"Saved JSON: {OUT_JSON_PATH}")
    print(f"Saved CSV : {OUT_CSV_PATH}\n")
    print_summary_and_samples(result)


if __name__ == "__main__":
    main()

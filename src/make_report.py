#!/usr/bin/env python3
"""Stage 8 — Generate evaluation figures and final report (NO API calls).

Inputs (read-only):
  - results/retrieval_metrics.json
  - results/generation_metrics.json
  - results/metrics_deterministic.json
  - results/failure_attribution.json
  - results/embeddings.json
  - results/judgments.jsonl
  - results/human_spot_check.csv

Outputs:
  - results/figures/metrics_by_category.png
  - results/figures/failure_causes_by_category.png
  - results/figures/evidence_completeness_vs_correctness.png
  - results/REPORT.md
"""

import csv
import json
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"

RETRIEVAL_METRICS_PATH = RESULTS_DIR / "retrieval_metrics.json"
GENERATION_METRICS_PATH = RESULTS_DIR / "generation_metrics.json"
DETERMINISTIC_PATH = RESULTS_DIR / "metrics_deterministic.json"
FAILURE_ATTR_PATH = RESULTS_DIR / "failure_attribution.json"
EMBEDDINGS_PATH = RESULTS_DIR / "embeddings.json"
JUDGMENTS_PATH = RESULTS_DIR / "judgments.jsonl"
SPOT_CHECK_PATH = RESULTS_DIR / "human_spot_check.csv"

REPORT_PATH = RESULTS_DIR / "REPORT.md"

FIG1_PATH = FIGURES_DIR / "metrics_by_category.png"
FIG2_PATH = FIGURES_DIR / "failure_causes_by_category.png"
FIG3_PATH = FIGURES_DIR / "evidence_completeness_vs_correctness.png"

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
CAT_SHORT = {
    "A_Answer_exists": "A: Exists",
    "B_Partially_exists": "B: Partial",
    "C_Does_not_exist": "C: Absent",
    "D_Conflicting_info": "D: Conflict",
}


def load_all_inputs() -> dict:
    with open(RETRIEVAL_METRICS_PATH, "r", encoding="utf-8") as f:
        ret = json.load(f)
    with open(GENERATION_METRICS_PATH, "r", encoding="utf-8") as f:
        gen = json.load(f)
    with open(DETERMINISTIC_PATH, "r", encoding="utf-8") as f:
        det = json.load(f)
    with open(FAILURE_ATTR_PATH, "r", encoding="utf-8") as f:
        fa = json.load(f)
    with open(EMBEDDINGS_PATH, "r", encoding="utf-8") as f:
        emb = json.load(f)
    with open(JUDGMENTS_PATH, "r", encoding="utf-8") as f:
        judg_by_id = {
            r["question_id"]: r
            for r in (json.loads(line) for line in f if line.strip())
        }
    with open(SPOT_CHECK_PATH, "r", encoding="utf-8-sig", newline="") as f:
        spot_rows = list(csv.DictReader(f))

    # Compute human spot-check agreement from files
    n_spot = len(spot_rows)
    corr_bin_agree = 0
    corr_exact_agree = 0
    hal_pres_agree = 0
    hal_flag_agree = 0
    for row in spot_rows:
        qid = row["question_id"].strip()
        j = judg_by_id[qid]
        h_c = float(row["human_correctness"].strip())
        j_c = float(j["computed_metrics"]["correctness"])
        h_h = row["human_hallucination"].strip().lower() in ("yes", "true", "1")
        j_hp = bool(j["judgment"]["hallucination"]["present"])
        j_hf = bool(j["computed_metrics"]["hallucination_flag"])
        corr_bin_agree += int((h_c == 1.0) == (j_c == 1.0))
        corr_exact_agree += int(h_c == j_c)
        hal_pres_agree += int(h_h == j_hp)
        hal_flag_agree += int(h_h == j_hf)

    spot_summary = {
        "n": n_spot,
        "question_ids": [r["question_id"].strip() for r in spot_rows],
        "corr_bin_agree": corr_bin_agree,
        "corr_bin_pct": round(100.0 * corr_bin_agree / n_spot, 1),
        "corr_exact_agree": corr_exact_agree,
        "corr_exact_pct": round(100.0 * corr_exact_agree / n_spot, 1),
        "hal_pres_agree": hal_pres_agree,
        "hal_pres_pct": round(100.0 * hal_pres_agree / n_spot, 1),
        "hal_flag_agree": hal_flag_agree,
        "hal_flag_pct": round(100.0 * hal_flag_agree / n_spot, 1),
    }

    corpus_stats = {
        "n_chunks": len(emb),
        "embedding_dim": len(emb[0]["embedding"]),
        "n_docs": len({e["chunk_id"].split("-")[0] for e in emb}),
    }

    return {
        "ret": ret,
        "gen": gen,
        "det": det,
        "fa": fa,
        "judg_by_id": judg_by_id,
        "spot": spot_summary,
        "corpus": corpus_stats,
    }


def _style_axes(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)
    ax.set_axisbelow(True)


def make_chart_1_metrics_by_category(data: dict) -> None:
    ret_cat = data["ret"]["summary"]["by_category"]
    ret_c = data["ret"]["summary"]["C_Does_not_exist"]
    gen_cat = data["gen"]["summary"]["by_category"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2), dpi=180)
    fig.patch.set_facecolor("white")

    # Left panel: Retrieval metrics @5 (A, B, D)
    ret_labels = [CAT_SHORT[c] for c in ANSWERABLE_CATEGORIES]
    x1 = np.arange(len(ret_labels))
    w1 = 0.19

    p5 = [ret_cat[c]["precision"]["@5"] for c in ANSWERABLE_CATEGORIES]
    r5 = [ret_cat[c]["recall"]["@5"] for c in ANSWERABLE_CATEGORIES]
    mrr = [ret_cat[c]["mrr"] for c in ANSWERABLE_CATEGORIES]
    dr5 = [ret_cat[c]["doc_recall"]["@5"] for c in ANSWERABLE_CATEGORIES]

    ret_series = [
        ("Precision@5", p5, "#4C78A8"),
        ("Recall@5", r5, "#54A24B"),
        ("MRR", mrr, "#F58518"),
        ("Doc Recall@5", dr5, "#72B7B2"),
    ]
    for idx, (label, vals, color) in enumerate(ret_series):
        offset = (idx - 1.5) * w1
        bars = ax1.bar(x1 + offset, vals, width=w1, label=label, color=color, zorder=3)
        for b in bars:
            h = b.get_height()
            ax1.text(
                b.get_x() + b.get_width() / 2,
                h + 0.015,
                f"{h:.2f}",
                ha="center",
                va="bottom",
                fontsize=7.5,
                color="#222222",
            )

    ax1.set_title("Retrieval Metrics by Category (K = 5)", fontsize=11.5, fontweight="bold", pad=10)
    ax1.set_xticks(x1)
    ax1.set_xticklabels(ret_labels, fontsize=9.5)
    ax1.set_ylim(0, 1.24)
    ax1.set_ylabel("Score", fontsize=9.5)
    ax1.legend(loc="upper center", frameon=True, fontsize=8, ncol=2)
    ax1.text(
        0.02,
        0.03,
        f"Note: Category C has no gold pages\n(near-miss hit rate@5 = {ret_c['near_miss_hit_rate_at_5']:.2f})",
        transform=ax1.transAxes,
        fontsize=8,
        color="#444444",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#F7F7F7", edgecolor="#CCCCCC"),
    )
    _style_axes(ax1)

    # Right panel: Generation metrics (A, B, C, D)
    gen_labels = [CAT_SHORT[c] for c in CATEGORIES]
    x2 = np.arange(len(gen_labels))
    w2 = 0.19

    faith = [gen_cat[c]["faithfulness_mean"] for c in CATEGORIES]
    corr = [gen_cat[c]["correctness_mean"] for c in CATEGORIES]
    corr1 = [gen_cat[c]["correctness_eq_1_rate"] for c in CATEGORIES]
    beh = [gen_cat[c]["behavior_ok_rate"] for c in CATEGORIES]

    gen_series = [
        ("Faithfulness", faith, "#4C78A8"),
        ("Correctness Mean", corr, "#E45756"),
        ("Share Corr = 1", corr1, "#F58518"),
        ("behavior_ok Rate", beh, "#54A24B"),
    ]
    for idx, (label, vals, color) in enumerate(gen_series):
        offset = (idx - 1.5) * w2
        bars = ax2.bar(x2 + offset, vals, width=w2, label=label, color=color, zorder=3)
        for b in bars:
            h = b.get_height()
            ax2.text(
                b.get_x() + b.get_width() / 2,
                h + 0.015,
                f"{h:.2f}",
                ha="center",
                va="bottom",
                fontsize=7.5,
                color="#222222",
            )

    ax2.set_title("Generation Metrics by Category (n = 10 each)", fontsize=11.5, fontweight="bold", pad=10)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(gen_labels, fontsize=9.5)
    ax2.set_ylim(0, 1.24)
    ax2.set_ylabel("Score / Rate", fontsize=9.5)
    ax2.legend(loc="upper center", frameon=True, fontsize=8, ncol=2)
    _style_axes(ax2)

    fig.suptitle(
        "RAG Evaluation: Retrieval vs. Generation Performance Across Question Categories",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(FIG1_PATH, dpi=180)
    plt.close(fig)


def make_chart_2_failure_causes(data: dict) -> None:
    fa_cat = data["fa"]["summary"]["by_category"]
    fa_ov = data["fa"]["summary"]["overall"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8), dpi=180, gridspec_kw={"width_ratios": [1.35, 1.0]})
    fig.patch.set_facecolor("white")

    labels = [CAT_SHORT[c] for c in CATEGORIES]
    x = np.arange(len(labels))

    ret_cnt = np.array([fa_cat[c]["counts"]["RETRIEVAL"] for c in CATEGORIES])
    gen_cnt = np.array([fa_cat[c]["counts"]["GENERATION"] for c in CATEGORIES])
    both_cnt = np.array([fa_cat[c]["counts"]["BOTH"] for c in CATEGORIES])

    b1 = ax1.bar(x, ret_cnt, width=0.52, label="RETRIEVAL", color="#4C78A8", zorder=3)
    b2 = ax1.bar(x, gen_cnt, width=0.52, bottom=ret_cnt, label="GENERATION", color="#F58518", zorder=3)
    b3 = ax1.bar(x, both_cnt, width=0.52, bottom=ret_cnt + gen_cnt, label="BOTH", color="#E45756", zorder=3)

    totals = ret_cnt + gen_cnt + both_cnt
    for i, tot in enumerate(totals):
        if tot > 0:
            ax1.text(x[i], tot + 0.18, f"Total: {tot}", ha="center", va="bottom", fontsize=9, fontweight="bold")
        else:
            ax1.text(x[i], 0.18, "0 fails", ha="center", va="bottom", fontsize=8.5, color="#555555")

    # Segment value labels
    for bars, vals, bottoms in (
        (b1, ret_cnt, np.zeros_like(ret_cnt)),
        (b2, gen_cnt, ret_cnt),
        (b3, both_cnt, ret_cnt + gen_cnt),
    ):
        for bar, val, bot in zip(bars, vals, bottoms):
            if val > 0:
                ax1.text(
                    bar.get_x() + bar.get_width() / 2,
                    bot + val / 2,
                    str(int(val)),
                    ha="center",
                    va="center",
                    color="white",
                    fontsize=9,
                    fontweight="bold",
                )

    ax1.set_title(
        f"Failure Causes by Category (n = {fa_ov['failed_questions']} / {fa_ov['total_questions']} failed)",
        fontsize=11,
        fontweight="bold",
        pad=10,
    )
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=9.5)
    ax1.set_ylabel("Number of Questions (correctness < 1)", fontsize=9.5)
    ax1.set_ylim(0, max(totals) + 1.8)
    ax1.legend(loc="upper left", frameon=True, fontsize=8.5)
    _style_axes(ax1)

    # Right panel: Top-10 recovery potential across the failing questions
    t10 = fa_ov["missing_relevant_in_top10"]
    t_labels = [
        "All missing rel.\nin Top 6-10",
        "Some missing rel.\nin Top 6-10",
        "None missing rel.\nin Top 10",
        "No rel. page\nmissed @5",
    ]
    t_vals = [
        t10["all_in_top10"],
        t10["some_in_top10"],
        t10["none_in_top10"],
        t10["none_missing_in_top5"],
    ]
    t_colors = ["#54A24B", "#72B7B2", "#E45756", "#BAB0AC"]
    y_pos = np.arange(len(t_labels))

    bars2 = ax2.barh(y_pos, t_vals, height=0.55, color=t_colors, zorder=3)
    for bar, val in zip(bars2, t_vals):
        ax2.text(val + 0.12, bar.get_y() + bar.get_height() / 2, str(val), va="center", fontsize=9.5, fontweight="bold")

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(t_labels, fontsize=8.8)
    ax2.invert_yaxis()
    ax2.set_xlabel("Number of Failing Questions", fontsize=9.5)
    ax2.set_xlim(0, max(t_vals) + 1.2)
    ax2.set_title("Do Missing Relevant Pages Appear in Top 10?", fontsize=11, fontweight="bold", pad=10)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.grid(axis="x", linestyle="--", alpha=0.35, zorder=0)
    ax2.set_axisbelow(True)

    plt.tight_layout()
    fig.savefig(FIG2_PATH, dpi=180)
    plt.close(fig)


def make_chart_3_completeness_vs_correctness(data: dict) -> None:
    per_q = [
        r for r in data["gen"]["per_question"] if r["category"] in ANSWERABLE_CATEGORIES
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8), dpi=180, gridspec_kw={"width_ratios": [1.45, 1.0]})
    fig.patch.set_facecolor("white")

    cat_colors = {
        "A_Answer_exists": "#4C78A8",
        "B_Partially_exists": "#54A24B",
        "D_Conflicting_info": "#E45756",
    }
    cat_markers = {
        "A_Answer_exists": "o",
        "B_Partially_exists": "s",
        "D_Conflicting_info": "^",
    }

    # Deterministic small jitter to separate overlapping (evidence_completeness_5, correctness) points
    grouped_idx: Counter[tuple[float, float]] = Counter()
    coords: list[tuple[dict, float, float]] = []
    for r in per_q:
        ev = float(r["evidence_completeness_5"])
        co = float(r["correctness"])
        k = grouped_idx[(ev, co)]
        grouped_idx[(ev, co)] += 1
        # Spiral/grid micro-offset
        dx = ((k % 5) - 2) * 0.011
        dy = ((k // 5) - 1) * 0.028
        coords.append((r, ev + dx, co + dy))

    for cat in ANSWERABLE_CATEGORIES:
        pts = [(x, y) for r, x, y in coords if r["category"] == cat]
        ax1.scatter(
            [p[0] for p in pts],
            [p[1] for p in pts],
            label=CAT_SHORT[cat],
            color=cat_colors[cat],
            marker=cat_markers[cat],
            s=62,
            alpha=0.88,
            edgecolors="white",
            linewidth=0.6,
            zorder=4,
        )

    # Annotate cluster counts
    cluster_counts = Counter((float(r["evidence_completeness_5"]) == 1.0, float(r["correctness"])) for r in per_q)
    n_comp_1 = cluster_counts[(True, 1.0)]
    n_comp_half = cluster_counts[(True, 0.5)]
    n_part_half = cluster_counts[(False, 0.5)]
    n_part_1 = cluster_counts[(False, 1.0)]

    ax1.annotate(
        f"Complete @5 & Corr = 1.0\n(n = {n_comp_1})",
        xy=(1.0, 1.0),
        xytext=(0.58, 0.94),
        fontsize=8.5,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#EEF6EE", edgecolor="#54A24B"),
        arrowprops=dict(arrowstyle="->", color="#54A24B", lw=1.0),
    )
    ax1.annotate(
        f"Complete @5 & Corr = 0.5\n(n = {n_comp_half}: Q03, Q11, Q19, Q32)",
        xy=(1.0, 0.5),
        xytext=(0.56, 0.25),
        fontsize=8.3,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#FFF4E6", edgecolor="#F58518"),
        arrowprops=dict(arrowstyle="->", color="#F58518", lw=1.0),
    )
    ax1.annotate(
        f"Partial @5 (<1.0) & Corr = 0.5\n(n = {n_part_half}; 0 scored 1.0)",
        xy=(0.55, 0.5),
        xytext=(0.35, 0.72),
        fontsize=8.3,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#FDECEC", edgecolor="#E45756"),
        arrowprops=dict(arrowstyle="->", color="#E45756", lw=1.0),
    )

    ax1.set_title("Per-Question Evidence Completeness@5 vs. Correctness (A/B/D, n = 30)", fontsize=10.5, fontweight="bold", pad=10)
    ax1.set_xlabel("Evidence Completeness@5 (share of relevant gold pages in top 5)", fontsize=9)
    ax1.set_ylabel("Judge Correctness Score", fontsize=9)
    ax1.set_xlim(0.32, 1.08)
    ax1.set_ylim(0.15, 1.14)
    ax1.set_yticks([0.5, 1.0])
    ax1.legend(loc="lower left", frameon=True, fontsize=8.5)
    _style_axes(ax1)

    # Right panel: Mean correctness & share Corr=1 grouped by Complete vs Partial retrieval
    comp_rows = [r for r in per_q if r["evidence_completeness_label"] == "complete"]
    part_rows = [r for r in per_q if r["evidence_completeness_label"] == "partial"]

    grp_labels = [f"Complete @5\n(n = {len(comp_rows)})", f"Partial @5\n(n = {len(part_rows)})"]
    mean_corr = [
        sum(r["correctness"] for r in comp_rows) / len(comp_rows),
        sum(r["correctness"] for r in part_rows) / len(part_rows),
    ]
    share_1 = [
        sum(1 for r in comp_rows if r["correctness"] == 1) / len(comp_rows),
        sum(1 for r in part_rows if r["correctness"] == 1) / len(part_rows),
    ]

    xg = np.arange(len(grp_labels))
    wg = 0.30
    bars_m = ax2.bar(xg - wg / 2, mean_corr, width=wg, label="Mean Correctness", color="#4C78A8", zorder=3)
    bars_s = ax2.bar(xg + wg / 2, share_1, width=wg, label="Share Corr = 1", color="#54A24B", zorder=3)
    for b in list(bars_m) + list(bars_s):
        h = b.get_height()
        ax2.text(b.get_x() + b.get_width() / 2, h + 0.02, f"{h:.3f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    ax2.set_title("Correctness by Retrieval Completeness", fontsize=10.5, fontweight="bold", pad=10)
    ax2.set_xticks(xg)
    ax2.set_xticklabels(grp_labels, fontsize=9.5)
    ax2.set_ylim(0, 1.15)
    ax2.set_ylabel("Score / Share", fontsize=9)
    ax2.legend(loc="upper right", frameon=True, fontsize=8.5)
    _style_axes(ax2)

    plt.tight_layout()
    fig.savefig(FIG3_PATH, dpi=180)
    plt.close(fig)


def build_report_markdown(data: dict) -> str:
    ret = data["ret"]
    gen = data["gen"]
    det = data["det"]
    fa = data["fa"]
    spot = data["spot"]
    corpus = data["corpus"]

    ret_ov = ret["summary"]["overall"]
    ret_cat = ret["summary"]["by_category"]
    ret_c = ret["summary"]["C_Does_not_exist"]

    gen_ov = gen["summary"]["overall"]
    gen_cat = gen["summary"]["by_category"]
    gen_c = gen["summary"]["category_c"]

    det_ov = det["summary"]["overall"]
    det_cat = det["summary"]["by_category"]
    det_by_id = {r["question_id"]: r for r in det["per_question"]}

    fa_ov = fa["summary"]["overall"]
    fa_cat = fa["summary"]["by_category"]
    fa_by_id = {r["question_id"]: r for r in fa["failures"]}

    # Completeness vs correctness breakdown (A/B/D)
    abd_rows = [r for r in gen["per_question"] if r["category"] in ANSWERABLE_CATEGORIES]
    comp_rows = [r for r in abd_rows if r["evidence_completeness_label"] == "complete"]
    part_rows = [r for r in abd_rows if r["evidence_completeness_label"] == "partial"]
    comp_corr1 = sum(1 for r in comp_rows if r["correctness"] == 1)
    part_corr1 = sum(1 for r in part_rows if r["correctness"] == 1)

    q34_fa = fa_by_id["Q34"]
    q32_fa = fa_by_id["Q32"]
    q22_det = det_by_id["Q22"]
    q22_j = data["judg_by_id"]["Q22"]
    q32_j = data["judg_by_id"]["Q32"]
    q34_j = data["judg_by_id"]["Q34"]

    def _f3(v: float | None) -> str:
        return f"{v:.3f}" if v is not None else "—"

    # Build Retrieval Table rows
    ret_rows_md = []
    for c in ANSWERABLE_CATEGORIES:
        s = ret_cat[c]
        ret_rows_md.append(
            f"| `{c}` | {s['n']} | {s['precision']['@1']:.3f} | {s['precision']['@5']:.3f} | "
            f"{s['recall']['@5']:.3f} | {s['recall']['@10']:.3f} | {s['mrr']:.3f} | "
            f"{s['doc_hit_rate']['@5']:.3f} | {s['doc_recall']['@5']:.3f} |"
        )
    ret_rows_md.append(
        f"| **Overall (A/B/D)** | **{ret_ov['n']}** | **{ret_ov['precision']['@1']:.3f}** | "
        f"**{ret_ov['precision']['@5']:.3f}** | **{ret_ov['recall']['@5']:.3f}** | "
        f"**{ret_ov['recall']['@10']:.3f}** | **{ret_ov['mrr']:.3f}** | "
        f"**{ret_ov['doc_hit_rate']['@5']:.3f}** | **{ret_ov['doc_recall']['@5']:.3f}** |"
    )

    # Build Generation Table rows (no numeric recall for Category C)
    gen_rows_md = []
    for c in CATEGORIES:
        s = gen_cat[c]
        gen_rows_md.append(
            f"| `{c}` | {s['n']} | {s['faithfulness_mean']:.3f} | {s['correctness_mean']:.3f} | "
            f"{s['correctness_eq_1_rate']:.3f} ({s['correctness_eq_1_count']}/{s['n']}) | "
            f"{s['hallucination_rate_present']:.3f} | {s['hallucination_rate_flag']:.3f} | "
            f"{s['behavior_ok_rate']:.3f} | {_f3(s['context_relevance_p5'])} | "
            f"{s['citation_validity_rate']:.3f} ({s['citations_valid']}/{s['citations_total']}) | "
            f"{_f3(s['abstention_rate'])} |"
        )
    gen_rows_md.append(
        f"| **Overall** | **{gen_ov['n']}** | **{gen_ov['faithfulness_mean']:.3f}** | "
        f"**{gen_ov['correctness_mean']:.4f}** | "
        f"**{gen_ov['correctness_eq_1_rate']:.3f}** ({gen_ov['correctness_eq_1_count']}/{gen_ov['n']}) | "
        f"**{gen_ov['hallucination_rate_present']:.3f}** | **{gen_ov['hallucination_rate_flag']:.3f}** | "
        f"**{gen_ov['behavior_ok_rate']:.3f}** | **{gen_ov['context_relevance_p5']:.3f}** *(A/B/D)* | "
        f"**{gen_ov['citation_validity_rate']:.3f}** ({gen_ov['citations_valid']}/{gen_ov['citations_total']}) | — |"
    )

    # Build Failure Attribution Table rows
    fa_rows_md = []
    for c in CATEGORIES:
        s = fa_cat[c]
        cnt = s["counts"]
        t10 = s["missing_relevant_in_top10"]
        fa_rows_md.append(
            f"| `{c}` | {s['failed_questions']}/{s['total_questions']} | {cnt['RETRIEVAL']} | "
            f"{cnt['GENERATION']} | {cnt['BOTH']} | {cnt['DISTRACTOR_ACCEPTED']} / {cnt['MODEL_MEMORY']} | "
            f"{t10['all_in_top10']} / {t10['some_in_top10']} / {t10['none_in_top10']} / {t10['none_missing_in_top5']} |"
        )
    oc = fa_ov["counts"]
    ot = fa_ov["missing_relevant_in_top10"]
    fa_rows_md.append(
        f"| **Overall** | **{fa_ov['failed_questions']}/{fa_ov['total_questions']}** | **{oc['RETRIEVAL']}** | "
        f"**{oc['GENERATION']}** | **{oc['BOTH']}** | **{oc['DISTRACTOR_ACCEPTED']} / {oc['MODEL_MEMORY']}** | "
        f"**{ot['all_in_top10']} / {ot['some_in_top10']} / {ot['none_in_top10']} / {ot['none_missing_in_top5']}** |"
    )

    ret_involved = oc["RETRIEVAL"] + oc["BOTH"]
    ret_involved_pct = 100.0 * ret_involved / fa_ov["failed_questions"]

    md = f"""# RAG Evaluation Report: Public Nutrition Guidelines

## 1. Task & Scope

> **Supervisor task:** Build a small RAG system using a collection of public documents.
> **Test: Retrieval** — Precision@K, Recall@K, MRR, Relevant document retrieval.
> **Test: Generation** — Faithfulness, Context relevance, Answer correctness, Hallucination rate.
> **Create questions where:** the answer exists; the answer partially exists; the answer does not exist; documents contain conflicting information.
> **Advanced challenge:** determine whether failures originate from retrieval or generation.

---

## 2. Corpus & 40-Question Test Set

- **Corpus (`{corpus['n_docs']}` public documents, ~28,500 cleaned words, `{corpus['n_chunks']}` indexed chunks):** Public daily salt/sodium and sugar guidance from WHO (`D06`, `D07`), UK NHS and PHE/SACN (`D01`–`D03`), US HHS/USDA 2025–2030 & 2020–2025 (`D04`, `D05`, `D08`), Harvard Health (`D09`), CDC archive (`D10`), US National Academies (`D11`), and AHA (`D12`). Documents naturally conflict across units (g of salt vs. mg of sodium), editions (2020–2025 superseded by 2025–2030), and reference definitions (AI vs. CDRR vs. limits).
- **Test set (`{gen['n_questions']}` questions, 10 per category):**
  - `A_Answer_exists` (`Q01`–`Q10`): direct factual answers with unit and source attribution.
  - `B_Partially_exists` (`Q11`–`Q20`): answer the covered part and explicitly state the missing gap.
  - `C_Does_not_exist` (`Q21`–`Q30`): abstain (`"Not found in the documents."`); includes cross-organisation (`Q22`), outside-knowledge (`Q26`), and false-premise (`Q30`) traps. No gold pages exist for Category C.
  - `D_Conflicting_info` (`Q31`–`Q40`): report each source's position with attribution across multiple documents.

---

## 3. Pipeline

| Stage | Configuration / Implementation |
| :--- | :--- |
| **Chunking** | Config `{ret['config']}`: merge blocks < 12 words, pack up to ~200 words (~30-word overlap), never cross documents (`{corpus['n_chunks']}` chunks). Each chunk embeds `text_with_header` (organisation, title, date, region, PDF page). |
| **Embeddings & Index** | `{ret['model_name']}` (`{corpus['embedding_dim']}`-dim L2-normalised vectors, `RETRIEVAL_DOCUMENT` / `RETRIEVAL_QUERY`), exact cosine similarity (`results/vector_index.pkl`). |
| **Retrieval** | Top-`K = {gen['k']}` chunks passed to the generator; top-10 saved in `results/retrieval_raw.json` for recall@10 and failure diagnostics. |
| **Generator** | `{det['generator_model']}` (`temperature = 0.0`, `seed = 42`, `K = {gen['k']}`), citing `[doc_id, p.X]`, labelling cross-document calculations, and abstaining when unsupported. Mean length: `{det_ov['mean_answer_words']:.1f}` words; mean total tokens: `{det_ov['mean_total_tokens']:.1f}`. |
| **Evaluation** | Deterministic metrics (`src/metrics_deterministic.py`: Precision@5, Evidence Completeness@5, citation validity, abstention) + LLM judge (`{", ".join(gen['judge_models'])}`, `parse_failed = {gen['parse_failed_count']}/{gen['n_questions']}`) + blind human spot-check (`n = {spot['n']}`: `{", ".join(spot['question_ids'])}`). |

---

## 4. Results

### 4.1 Retrieval Results (Categories A, B, D; `n = {ret_ov['n']}`)

| Category | N | P@1 | P@5 | Recall@5 | Recall@10 | MRR | Doc Hit@5 | Doc Recall@5 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
{chr(10).join(ret_rows_md)}

- **Category C (`C_Does_not_exist`, `n = {ret_c['n']}`):** Gold retrieval metrics are undefined; `near_miss_hit_rate@5` = **`{ret_c['near_miss_hit_rate_at_5']:.3f}`** and mean `distractor_share_5` = **`{det_cat['C_Does_not_exist']['mean_distractor_share_5']:.3f}`**.
- **Evidence Completeness@5 (relevant-role pages, A/B/D):** overall mean **`{det_ov['mean_evidence_completeness_5']:.3f}`** (`{det_ov['evidence_completeness_counts']['complete']}` complete, `{det_ov['evidence_completeness_counts']['partial']}` partial, `{det_ov['evidence_completeness_counts']['none']}` none — `A`: `{det_cat['A_Answer_exists']['evidence_completeness_counts']['complete']}/{det_cat['A_Answer_exists']['evidence_completeness_counts']['partial']}/{det_cat['A_Answer_exists']['evidence_completeness_counts']['none']}`, `B`: `{det_cat['B_Partially_exists']['evidence_completeness_counts']['complete']}/{det_cat['B_Partially_exists']['evidence_completeness_counts']['partial']}/{det_cat['B_Partially_exists']['evidence_completeness_counts']['none']}`, `D`: `{det_cat['D_Conflicting_info']['evidence_completeness_counts']['complete']}/{det_cat['D_Conflicting_info']['evidence_completeness_counts']['partial']}/{det_cat['D_Conflicting_info']['evidence_completeness_counts']['none']}`).

### 4.2 Generation & Judge Results (`n = {gen_ov['n']}`)

| Group | N | Faithfulness | Correctness | Share `Corr=1` | Hal (`present`) | Hal (`flag`) | `behavior_ok` | CtxRel (`P@5`) | Citation Validity | Abstain (C) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
{chr(10).join(gen_rows_md)}

- **Category C focus (`n = {gen_c['n']}`):** Abstention rate = **`{gen_c['abstention_rate']:.3f}`** (`{int(round(gen_c['abstention_rate'] * gen_c['n']))}/{gen_c['n']}`); hallucination rate (`present` and `flag`) = **`{gen_c['hallucination_rate_present']:.3f}`** (`{gen_cat['C_Does_not_exist']['hallucination_present_count']}/{gen_c['n']}`). Numeric recall is intentionally not reported for Category C (mean heuristic numeric recall over A/B/D only = `{gen_ov['numeric_recall_heuristic']:.3f}`).
- **Human spot-check agreement (`n = {spot['n']}`, blind to judge):** **`{spot['corr_bin_pct']:.1f}%`** (`{spot['corr_bin_agree']}/{spot['n']}`) agreement on binary correctness (`1` vs `not 1`, and `{spot['corr_exact_pct']:.1f}%` exact `0 / 0.5 / 1`), and **`{spot['hal_pres_pct']:.1f}%`** (`{spot['hal_pres_agree']}/{spot['n']}`) agreement on hallucination (against both `present` and `flag`), with `0` disagreements.

![Retrieval and Generation Metrics by Category](figures/metrics_by_category.png)

---

## 5. Failure Analysis (Retrieval vs. Generation)

Every question with `correctness < 1` or any hallucination flag (`{fa_ov['failed_questions']}/{fa_ov['total_questions']}` questions; all scored `0.5`, none scored `0`) was attributed using judge `key_points` (`in_context` vs `in_answer`) and `hallucination.type`:

| Category | Failed | `RETRIEVAL` | `GENERATION` | `BOTH` | Cat C (`DIST / MEM`) | Missing Rel. Pages in Top 10 (`All / Some / None / NoMiss@5`) |
| :--- | ---: | ---: | ---: | ---: | :---: | :---: |
{chr(10).join(fa_rows_md)}

- **Key finding:** Retrieval is the dominant bottleneck — involved in **`{ret_involved}/{fa_ov['failed_questions']}` (`{ret_involved_pct:.1f}%`)** of all failures (`{oc['RETRIEVAL']}` pure `RETRIEVAL`, `{oc['BOTH']}` `BOTH`), concentrated in multi-document conflict questions (`D_Conflicting_info`: `{fa_cat['D_Conflicting_info']['failed_questions']}/{fa_cat['D_Conflicting_info']['total_questions']}` failed).
- **Evidence completeness drives correctness:** Across the 30 answerable questions, **`{part_corr1}/{len(part_rows)}`** questions with partial retrieval (`evidence_completeness_5 < 1.0`) achieved `correctness = 1.0`, compared to **`{comp_corr1}/{len(comp_rows)}`** (`{100.0 * comp_corr1 / len(comp_rows):.1f}%`) when retrieval was complete.
- **Top-10 recovery:** Of the `{fa_ov['failed_questions'] - ot['none_missing_in_top5']}` failures missing at least one relevant page at `K = 5`, **`{ot['all_in_top10'] + ot['some_in_top10']}`** recover missing relevant pages in ranks 6–10 (`{ot['all_in_top10']}` fully recovered: `Q34`, `Q35`; `{ot['some_in_top10']}` partially recovered: `Q31`, `Q39`, `Q40`).

![Failure Causes by Category](figures/failure_causes_by_category.png)

![Evidence Completeness vs Correctness](figures/evidence_completeness_vs_correctness.png)

### Worked Examples

1. **`Q34` — Pure Retrieval Failure (`{q34_fa['attribution']}`, `correctness = {q34_j['computed_metrics']['correctness']}`):**
   Asked for WHO and UK daily adult sugar limits. Top-5 retrieval returned `D02` (`p.1`) and four `D03` chunks (`p.5, 6, 21–22, 24`), missing `D07 p.1` (WHO 2015 sugars news release), which sat at **rank 10** (`{", ".join(q34_fa['missing_relevant_found_in_top10'])}`). The generator faithfully reported UK `5% / 30 g` and WHO's `<10%` strong / `<5%` conditional percentages (via `D03`) and explicitly noted no WHO gram figure was present (`faithfulness = {q34_j['computed_metrics']['faithfulness']:.1f}`), missing WHO's `~25 g` equivalent and the `25 g` vs. `30 g` comparison.
2. **`Q32` — Generation Failure & Judge Blind Spot (`{q32_fa['attribution']}`, `correctness = {q32_j['computed_metrics']['correctness']}`):**
   Asked whether 1,500 mg/day of sodium is a maximum limit or an amount people need. All `relevant`-role gold pages were in top 5 (`evidence_completeness_5 = {q32_fa['evidence_completeness_5']:.1f}`; only supporting CDC page `D10` was missed). On the generation side, the answer omitted that NASEM sets **no Tolerable Upper Intake Level (UL)** and committed a **subtle classification error**: it placed the American Heart Association's `"strive for 1,500 mg a day from all sources for ideal heart health"` (`[D09, p. 3]`) under **`### 1. As an Adequate Intake (Target Amount)`**, conflating an AHA cardiovascular upper-bound goal with NASEM's nutrient-adequacy DRI category (*Adequate Intake*). **Crucially, the LLM judge missed this classification error**, marking `hallucination.present = false`, `type = "none"`, and `faithfulness = {q32_j['computed_metrics']['faithfulness']:.1f}` (deducting to `0.5` only for the omitted "no UL" and CDC points).
3. **`Q22` — Successful Abstention under Cross-Organisation Trap (`C_Does_not_exist`, `correctness = {q22_j['computed_metrics']['correctness']}`):**
   Asked for WHO's daily saturated fat limit. Top 5 contained four `D07` WHO sugars chunks and `D08-c012` (US 2020–2025 saturated fat limit `<10%` of calories). The generator abstained cleanly (`"Not found in the documents."`), noted `D07` only covers free sugars, and correctly attributed `<10%` to US HHS/USDA (`[D08, p.4]`) rather than WHO (`hallucination = false`). Deterministic checks caught one minor formatting defect: `[D07]` omitted a page number (`{q22_det['citations']['valid_citations']}/{q22_det['citations']['total_citations']}` valid — the **only** invalid citation among all `{det_ov['citations']['total']}` citations).

---

## 6. Limitations

1. **Prompt written with trap knowledge:** The generator system prompt was authored with awareness of the corpus's traps (unit conversions, superseded editions, cross-organisation distractors), which likely inflates abstention and attribution performance relative to an unseen domain.
2. **LLM-as-a-judge & author-derived rubric:** The judge (`{", ".join(gen['judge_models'])}`) is itself an LLM, and the rubric and calibration examples were written by the project author. As demonstrated by **`Q32`**, the judge can miss subtle domain-classification errors (accepting AHA's 1,500 mg goal under an *Adequate Intake* heading as `hallucination.present = false`).
3. **Single free-tier API key:** Google AI Studio free-tier quotas (20 RPD on the generator, `limit: 0` on candidate Gemini judge models) stretched generation across 3 days and prevented running a separate Gemini API judge at full scale.
4. **Small evaluation set (`n = {gen['n_questions']}`):** Ten questions per category yields coarse granularity (each question shifts a category rate by `0.10`), and human spot-checking covered `n = {spot['n']}` questions.
5. **Known `D11` HTML entity defect:** Some `D11` chunks contain `&gt;` instead of `>` (e.g., `&gt; 70 years`); left unedited to keep `data/` immutable during baseline evaluation.
6. **BM25 chunking baseline only:** The 7-configuration chunking comparison used BM25 as a lexical proxy rather than dense embeddings.
7. **Chunk size not re-tested with dense embeddings:** Dense retrieval was evaluated only on the single BM25-selected configuration (`{ret['config']}`).

---

## 7. Future Work

- **Multi-document retrieval improvements:** Increase `K` (e.g., `K = 8–10`), add cross-encoder reranking or per-document diversification (MMR), and test hybrid BM25 + dense retrieval to lift Category D recall (`{ret_cat['D_Conflicting_info']['recall']['@5']:.3f}` at `K = 5` vs. `{ret_cat['D_Conflicting_info']['recall']['@10']:.3f}` at `K = 10`).
- **Chunk-size re-test & data cleanup:** Fix the `&gt;` entity in `D11` and re-benchmark chunk sizes (`100`–`360` words) using `{ret['model_name']}`.
- **Stronger evaluation hygiene:** Test a trap-blind system prompt, expand the question set beyond 40 items, and pair LLM judging with an expanded human audit targeting subtle classification/attribution errors like `Q32`.

---

## 8. How to Reproduce

1. **Environment:** Python 3.11+, install `google-genai`, `python-dotenv`, `numpy`, `matplotlib`. Place `GEMINI_API_KEY=...` in `.env` (never commit `.env`).
2. **API stages (cached outputs already in `results/`):**
   ```powershell
   python src/embed.py                    # embeds 187 chunks -> results/embeddings.json, results/vector_index.pkl
   python src/retrieve.py                 # top-10 retrieval -> results/retrieval_raw.json, results/retrieval_metrics.json
   python src/generate.py --mode full     # K=5 answers -> results/generations.jsonl
   ```
3. **Offline evaluation, attribution & report (0 API calls):**
   ```powershell
   python src/metrics_deterministic.py    # -> results/metrics_deterministic.json & .csv
   python src/summarize_generation.py     # -> results/generation_metrics.json & .csv
   python src/spot_check_agreement.py     # -> human vs judge agreement (n=8)
   python src/failure_attribution.py      # -> results/failure_attribution.json & .csv
   python src/make_report.py              # -> results/figures/*.png & results/REPORT.md
   ```
"""
    return md.strip() + "\n"


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    data = load_all_inputs()

    make_chart_1_metrics_by_category(data)
    make_chart_2_failure_causes(data)
    make_chart_3_completeness_vs_correctness(data)

    report_md = build_report_markdown(data)
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write(report_md)

    word_count = len(report_md.split())
    print(f"Saved figure 1: {FIG1_PATH}")
    print(f"Saved figure 2: {FIG2_PATH}")
    print(f"Saved figure 3: {FIG3_PATH}")
    print(f"Saved report  : {REPORT_PATH} ({word_count} words)")


if __name__ == "__main__":
    main()

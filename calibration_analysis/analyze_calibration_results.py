#!/usr/bin/env python3
"""Analyze LLM adjudication results for no-reference risk calibration."""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_JUDGED = PACKAGE_ROOT / "calibration_set" / "judge_outputs" / "calibration_sample_3000_judged.json"
DEFAULT_FEATURES = PACKAGE_ROOT / "full_corpus_metrics" / "full_corpus_features.csv"
DEFAULT_OUT_JSON = Path(__file__).resolve().parent / "calibration_analysis_summary.json"
DEFAULT_OUT_MD = Path(__file__).resolve().parent / "calibration_analysis.md"
DEFAULT_OUT_CURVES = Path(__file__).resolve().parent / "calibration_review_budget_curves.csv"

BUDGETS = [0.01, 0.05, 0.10, 0.20, 0.30]
STRATUM_ORDER = [
    "very_high",
    "high",
    "upper_mid_20_40",
    "medium",
    "lower_mid_60_80",
    "low",
]
METRICS = {
    "preliminary_risk_score": {"direction": "desc", "label": "Composite cheap risk score"},
    "source_novelty_index": {"direction": "desc", "label": "Source novelty only"},
    "candidate_distance_to_peer_centroid": {"direction": "desc", "label": "Peer-centroid distance"},
    "source_candidate_distance": {"direction": "desc", "label": "Source-candidate distance"},
    "normalized_peer_centroid_drift": {"direction": "desc", "label": "Normalized peer drift"},
    "sujato_candidate_distance": {"direction": "desc", "label": "Sujato-candidate distance (reference-aided calibration only)"},
}


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def display_path(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(PACKAGE_ROOT))
    except ValueError:
        return str(path)


def wilson(k: int, n: int, z: float = 1.959963984540054) -> dict[str, float | int | None]:
    if n <= 0:
        return {"n": 0, "count": k, "p": None, "lo": None, "hi": None}
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / denom
    return {"n": n, "count": k, "p": p, "lo": max(0.0, center - half), "hi": min(1.0, center + half)}


def fmt_pct(value: float | None, digits: int = 1) -> str:
    if value is None:
        return "n/a"
    return f"{100 * value:.{digits}f}%"


def load_judged_items(path: Path) -> list[dict[str, Any]]:
    data = read_json(path)
    rows = []
    for item in data["items"]:
        panel = item.get("panel_adjudication")
        if not panel:
            raise RuntimeError(f"Missing panel adjudication for {item.get('calibration_id')}")
        features = item["features"]
        rows.append(
            {
                "calibration_id": item["calibration_id"],
                "passage_id": item["passage_id"],
                "model": item["model"],
                "risk_stratum": item["risk_stratum"],
                "novelty_band": item["novelty_band"],
                "panel_label": panel["panel_primary_label"],
                "panel_severity": panel["panel_severity"],
                "is_error": bool(panel["is_error"]),
                "is_major": bool(panel["is_major_error"]),
                "is_minor": bool(panel["is_error"]) and panel["panel_severity"] == "MINOR",
                "unanimous_primary": bool(panel["unanimous_primary_label"]),
                "severity_disagreement": bool(panel["severity_disagreement"]),
                **{metric: float(features[metric]) for metric in METRICS if metric in features},
                "risk_rank": int(features["risk_rank"]),
                "hard_anomaly": bool(features["hard_anomaly"]),
            }
        )
    return rows


def load_full_feature_ranks(path: Path) -> dict[tuple[str, str], dict[str, Any]]:
    rows = {}
    with path.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        values = defaultdict(list)
        raw_rows = []
        for row in reader:
            raw_rows.append(row)
            for feature in ["source_novelty_index", "candidate_distance_to_peer_centroid", "source_candidate_distance"]:
                values[feature].append(float(row[feature]))
        stats = {
            feature: {"mean": statistics.fmean(vals), "std": statistics.stdev(vals)}
            for feature, vals in values.items()
        }
        scored = []
        for row in raw_rows:
            score = sum(
                (float(row[feature]) - stats[feature]["mean"]) / stats[feature]["std"]
                for feature in ["source_novelty_index", "candidate_distance_to_peer_centroid", "source_candidate_distance"]
            )
            row["preliminary_risk_score"] = score
            row["hard_anomaly"] = str(row["hard_anomaly"]).lower() == "true"
            scored.append(row)
        ranked = sorted(
            scored,
            key=lambda row: (
                row["hard_anomaly"],
                row["preliminary_risk_score"],
                float(row["candidate_distance_to_peer_centroid"]),
                float(row["source_candidate_distance"]),
                float(row["source_novelty_index"]),
                row["model"],
                row["passage_id"],
            ),
            reverse=True,
        )
        for rank, row in enumerate(ranked, start=1):
            rows[(row["model"], row["passage_id"])] = {"risk_rank": rank, "risk_score": row["preliminary_risk_score"]}
    return rows


def prevalence_by_group(rows: list[dict[str, Any]], group_key: str) -> dict[str, dict[str, Any]]:
    out = {}
    groups = sorted({row[group_key] for row in rows})
    for group in groups:
        subset = [row for row in rows if row[group_key] == group]
        major = sum(row["is_major"] for row in subset)
        minor = sum(row["is_minor"] for row in subset)
        error = sum(row["is_error"] for row in subset)
        out[str(group)] = {
            "n": len(subset),
            "major": wilson(major, len(subset)),
            "minor": wilson(minor, len(subset)),
            "error": wilson(error, len(subset)),
        }
    return out


def stratum_population_sizes(full_n: int) -> dict[str, int]:
    top20 = math.ceil(0.20 * full_n)
    top40 = math.ceil(0.40 * full_n)
    top60 = math.ceil(0.60 * full_n)
    top80 = math.ceil(0.80 * full_n)
    return {
        "very_high": 500,
        "high": top20 - 500,
        "upper_mid_20_40": top40 - top20,
        "medium": top60 - top40,
        "lower_mid_60_80": top80 - top60,
        "low": full_n - top80,
    }


def stratified_full_corpus_estimates(rows: list[dict[str, Any]], full_n: int) -> dict[str, Any]:
    """Estimate full-corpus prevalence from the six risk strata.

    The top-500 stratum is a census and contributes no sampling variance. Other
    strata use a standard stratified-proportion standard error with finite
    population correction.
    """
    populations = stratum_population_sizes(full_n)
    by_stratum = {stratum: [row for row in rows if row["risk_stratum"] == stratum] for stratum in STRATUM_ORDER}
    missing = [stratum for stratum, subset in by_stratum.items() if not subset]
    if missing:
        raise RuntimeError(f"Missing labeled rows for strata: {missing}")

    out: dict[str, Any] = {"population_sizes": populations, "labels": {}}
    for label, key in [("major", "is_major"), ("minor", "is_minor"), ("error", "is_error")]:
        weighted_count = 0.0
        variance = 0.0
        stratum_details = {}
        for stratum in STRATUM_ORDER:
            subset = by_stratum[stratum]
            n_sample = len(subset)
            n_pop = populations[stratum]
            k = sum(bool(row[key]) for row in subset)
            p = k / n_sample
            weighted_count += n_pop * p
            if n_sample < n_pop:
                fpc = (n_pop - n_sample) / max(1, n_pop - 1)
                variance += ((n_pop / full_n) ** 2) * (p * (1 - p) / n_sample) * fpc
            stratum_details[stratum] = {
                "population_n": n_pop,
                "sample_n": n_sample,
                "sample_count": k,
                "sample_rate": p,
                "estimated_count": n_pop * p,
            }
        proportion = weighted_count / full_n
        se = math.sqrt(variance)
        out["labels"][label] = {
            "estimated_count": weighted_count,
            "estimated_proportion": proportion,
            "se": se,
            "ci95_lo": max(0.0, proportion - 1.959963984540054 * se),
            "ci95_hi": min(1.0, proportion + 1.959963984540054 * se),
            "strata": stratum_details,
        }
    return out


def stratum_boundary_budget_estimates(rows: list[dict[str, Any]], full_n: int) -> list[dict[str, Any]]:
    estimates = stratified_full_corpus_estimates(rows, full_n)
    populations = estimates["population_sizes"]
    cumulative_strata = [
        ("top_20_percent", ["very_high", "high"]),
        ("top_40_percent", ["very_high", "high", "upper_mid_20_40"]),
        ("top_60_percent", ["very_high", "high", "upper_mid_20_40", "medium"]),
        ("top_80_percent", ["very_high", "high", "upper_mid_20_40", "medium", "lower_mid_60_80"]),
        ("top_100_percent", STRATUM_ORDER),
    ]
    out = []
    for label, strata in cumulative_strata:
        reviewed_n = sum(populations[stratum] for stratum in strata)
        row = {
            "budget_label": label,
            "reviewed_n": reviewed_n,
            "reviewed_share": reviewed_n / full_n,
        }
        for error_label in ["major", "minor", "error"]:
            total = estimates["labels"][error_label]["estimated_count"]
            caught = sum(
                estimates["labels"][error_label]["strata"][stratum]["estimated_count"]
                for stratum in strata
            )
            row[f"{error_label}_estimated_caught"] = caught
            row[f"{error_label}_estimated_recall"] = caught / total if total else None
            row[f"{error_label}_estimated_precision"] = caught / reviewed_n if reviewed_n else None
        out.append(row)
    return out


def labeled_sample_budget_curves(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    total_major = sum(row["is_major"] for row in rows)
    total_minor = sum(row["is_minor"] for row in rows)
    total_error = sum(row["is_error"] for row in rows)
    curves = []
    for metric, spec in METRICS.items():
        reverse = spec["direction"] == "desc"
        ranked = sorted(rows, key=lambda row: row[metric], reverse=reverse)
        for budget in BUDGETS:
            n_reviewed = max(1, math.ceil(budget * len(ranked)))
            reviewed = ranked[:n_reviewed]
            major = sum(row["is_major"] for row in reviewed)
            minor = sum(row["is_minor"] for row in reviewed)
            error = sum(row["is_error"] for row in reviewed)
            curves.append(
                {
                    "analysis_scope": "labeled_sample_ranking",
                    "metric": metric,
                    "metric_label": spec["label"],
                    "budget": budget,
                    "reviewed_n": n_reviewed,
                    "reviewed_share": n_reviewed / len(ranked),
                    "major_caught": major,
                    "minor_caught": minor,
                    "error_caught": error,
                    "total_major_in_scope": total_major,
                    "total_minor_in_scope": total_minor,
                    "total_error_in_scope": total_error,
                    "major_recall": major / total_major if total_major else None,
                    "minor_recall": minor / total_minor if total_minor else None,
                    "error_recall": error / total_error if total_error else None,
                    "major_precision": major / n_reviewed,
                    "minor_precision": minor / n_reviewed,
                    "error_precision": error / n_reviewed,
                    "major_precision_wilson": wilson(major, n_reviewed),
                    "minor_precision_wilson": wilson(minor, n_reviewed),
                    "error_precision_wilson": wilson(error, n_reviewed),
                }
            )
    return curves


def operational_top_rank_estimates(rows: list[dict[str, Any]], full_n: int) -> list[dict[str, Any]]:
    """Estimate observed precision in full-corpus top-risk budgets.

    Top 1% is exhaustive because the first 500 ranks were fully labeled and
    1% of 46,479 is 465. Larger budgets are based on the labeled subset within
    that budget and should be interpreted as observed labeled-subset precision,
    not full-corpus recall.
    """
    by_rank = {row["risk_rank"]: row for row in rows}
    out = []
    for budget in BUDGETS:
        top_n = math.ceil(budget * full_n)
        labeled = [row for row in rows if row["risk_rank"] <= top_n]
        major = sum(row["is_major"] for row in labeled)
        minor = sum(row["is_minor"] for row in labeled)
        error = sum(row["is_error"] for row in labeled)
        exhaustive = top_n <= 500
        out.append(
            {
                "analysis_scope": "full_corpus_top_rank_labeled_subset",
                "metric": "preliminary_risk_rank",
                "budget": budget,
                "full_corpus_top_n": top_n,
                "labeled_n_in_budget": len(labeled),
                "labeled_coverage_of_budget": len(labeled) / top_n,
                "exhaustive_labeled_budget": exhaustive,
                "major_count_labeled": major,
                "minor_count_labeled": minor,
                "error_count_labeled": error,
                "major_precision_labeled": major / len(labeled) if labeled else None,
                "minor_precision_labeled": minor / len(labeled) if labeled else None,
                "error_precision_labeled": error / len(labeled) if labeled else None,
                "major_precision_wilson": wilson(major, len(labeled)),
                "minor_precision_wilson": wilson(minor, len(labeled)),
                "error_precision_wilson": wilson(error, len(labeled)),
                "interpretation": (
                    "Exact for the labeled top-ranked budget."
                    if exhaustive
                    else "Observed precision among labeled items inside this full-corpus top-risk budget; not full-corpus recall."
                ),
            }
        )
    return out


def auc_pairwise(rows: list[dict[str, Any]], metric: str, positive_key: str, negative_filter) -> dict[str, Any]:
    positives = [row[metric] for row in rows if row[positive_key]]
    negatives = [row[metric] for row in rows if negative_filter(row)]
    if not positives or not negatives:
        return {"n_positive": len(positives), "n_negative": len(negatives), "auc": None}
    wins = 0.0
    for p in positives:
        for n in negatives:
            if p > n:
                wins += 1
            elif p == n:
                wins += 0.5
    return {"n_positive": len(positives), "n_negative": len(negatives), "auc": wins / (len(positives) * len(negatives))}


def metric_auc_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    out = {}
    for metric in METRICS:
        out[metric] = {
            "major_vs_non_major": auc_pairwise(rows, metric, "is_major", lambda row: not row["is_major"]),
            "error_vs_valid": auc_pairwise(rows, metric, "is_error", lambda row: not row["is_error"]),
            "major_vs_valid": auc_pairwise(rows, metric, "is_major", lambda row: not row["is_error"]),
            "major_vs_minor": auc_pairwise(rows, metric, "is_major", lambda row: row["is_minor"]),
        }
    return out


def write_curves_csv(path: Path, curves: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    flat_rows = []
    for row in curves:
        flat = {}
        for key, value in row.items():
            if isinstance(value, dict):
                for subkey, subvalue in value.items():
                    flat[f"{key}_{subkey}"] = subvalue
            else:
                flat[key] = value
        flat_rows.append(flat)
    fields = sorted({key for row in flat_rows for key in row})
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(flat_rows)


def write_markdown(path: Path, summary: dict[str, Any]) -> None:
    lines = []
    lines.append("# Calibration Analysis\n")
    lines.append(f"Created: {summary['metadata']['created_at']}\n")
    lines.append("## Headline\n")
    overall = summary["overall_panel"]
    lines.append(
        f"The LLM panel labeled {overall['major']['count']} / {overall['n']} items as major errors "
        f"({fmt_pct(overall['major']['p'])}, 95% Wilson {fmt_pct(overall['major']['lo'])}-{fmt_pct(overall['major']['hi'])}). "
        f"Total errors were {overall['error']['count']} / {overall['n']} "
        f"({fmt_pct(overall['error']['p'])}).\n"
    )
    lines.append("## Error Rate By Risk Stratum\n")
    lines.append("| Stratum | n | Major % (95% CI) | Minor % (95% CI) | Any error % (95% CI) |")
    lines.append("|---|---:|---:|---:|---:|")
    for stratum in STRATUM_ORDER:
        row = summary["by_risk_stratum"][stratum]
        lines.append(
            f"| {stratum} | {row['n']} | "
            f"{fmt_pct(row['major']['p'])} ({fmt_pct(row['major']['lo'])}-{fmt_pct(row['major']['hi'])}) | "
            f"{fmt_pct(row['minor']['p'])} ({fmt_pct(row['minor']['lo'])}-{fmt_pct(row['minor']['hi'])}) | "
            f"{fmt_pct(row['error']['p'])} ({fmt_pct(row['error']['lo'])}-{fmt_pct(row['error']['hi'])}) |"
        )
    lines.append("")
    lines.append("## Stratified Full-Corpus Prevalence Estimate\n")
    lines.append("These estimates weight each labeled risk stratum by its actual size in the 46,479-instance full corpus. The top-500 stratum is fully labeled; the other strata are sampled.\n")
    lines.append("| Label | Estimated count | Estimated % (approx. 95% CI) |")
    lines.append("|---|---:|---:|")
    for label in ["major", "minor", "error"]:
        row = summary["stratified_full_corpus_estimates"]["labels"][label]
        lines.append(
            f"| {label} | {row['estimated_count']:.1f} | "
            f"{fmt_pct(row['estimated_proportion'])} ({fmt_pct(row['ci95_lo'])}-{fmt_pct(row['ci95_hi'])}) |"
        )
    lines.append("")
    lines.append("## Stratum-Boundary Review Estimates\n")
    lines.append("These estimates use the six-stratum design and therefore apply most cleanly at broad risk-boundary budgets. Narrow budgets such as 5% and 10% still require finer sampling inside the 1-20% high-risk region for equally clean extrapolation.\n")
    lines.append("| Budget region | Reviewed | Major recall | Major precision | Error recall | Error precision |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for row in summary["stratum_boundary_budget_estimates"]:
        lines.append(
            f"| {row['budget_label']} | {row['reviewed_n']} ({fmt_pct(row['reviewed_share'])}) | "
            f"{fmt_pct(row['major_estimated_recall'])} | {fmt_pct(row['major_estimated_precision'])} | "
            f"{fmt_pct(row['error_estimated_recall'])} | {fmt_pct(row['error_estimated_precision'])} |"
        )
    lines.append("")
    lines.append("## Labeled-Sample Review Budget Curves\n")
    lines.append("These curves compare ranking metrics inside the 3,000-item labeled calibration sample. They are useful for comparing metrics, but they are not full-corpus prevalence estimates.\n")
    lines.append("| Metric | Budget | Reviewed | Major recall | Major precision (95% CI) | Error recall | Error precision (95% CI) |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    curves = [
        row
        for row in summary["review_budget_curves"]
        if row["analysis_scope"] == "labeled_sample_ranking"
        and row["metric"] in {"preliminary_risk_score", "candidate_distance_to_peer_centroid", "source_candidate_distance", "source_novelty_index"}
    ]
    for row in curves:
        lines.append(
            f"| {row['metric']} | {fmt_pct(row['budget'], 0)} | {row['reviewed_n']} | "
            f"{fmt_pct(row['major_recall'])} | "
            f"{fmt_pct(row['major_precision'])} ({fmt_pct(row['major_precision_wilson']['lo'])}-{fmt_pct(row['major_precision_wilson']['hi'])}) | "
            f"{fmt_pct(row['error_recall'])} | "
            f"{fmt_pct(row['error_precision'])} ({fmt_pct(row['error_precision_wilson']['lo'])}-{fmt_pct(row['error_precision_wilson']['hi'])}) |"
        )
    lines.append("")
    lines.append("## Full-Corpus Top-Rank Estimates\n")
    lines.append("These use the actual full-corpus preliminary risk rank. The 1% budget is fully labeled because the top 500 tail was exhaustively adjudicated. Larger budgets are labeled-subset estimates only unless they align with the broad stratum-boundary estimates above.\n")
    lines.append("| Budget | Full top-n | Labeled n | Coverage | Major precision (95% CI) | Error precision (95% CI) | Note |")
    lines.append("|---:|---:|---:|---:|---:|---:|---|")
    for row in summary["operational_top_rank_estimates"]:
        lines.append(
            f"| {fmt_pct(row['budget'], 0)} | {row['full_corpus_top_n']} | {row['labeled_n_in_budget']} | "
            f"{fmt_pct(row['labeled_coverage_of_budget'])} | "
            f"{fmt_pct(row['major_precision_labeled'])} ({fmt_pct(row['major_precision_wilson']['lo'])}-{fmt_pct(row['major_precision_wilson']['hi'])}) | "
            f"{fmt_pct(row['error_precision_labeled'])} ({fmt_pct(row['error_precision_wilson']['lo'])}-{fmt_pct(row['error_precision_wilson']['hi'])}) | "
            f"{row['interpretation']} |"
        )
    lines.append("")
    lines.append("## AUC Summary\n")
    lines.append("| Metric | Major vs non-major | Error vs valid | Major vs valid | Major vs minor |")
    lines.append("|---|---:|---:|---:|---:|")
    for metric, row in summary["metric_auc_summary"].items():
        lines.append(
            f"| {metric} | "
            f"{row['major_vs_non_major']['auc']:.3f} | "
            f"{row['error_vs_valid']['auc']:.3f} | "
            f"{row['major_vs_valid']['auc']:.3f} | "
            f"{row['major_vs_minor']['auc']:.3f} |"
        )
    lines.append("")
    lines.append("## Interpretation Notes\n")
    for note in summary["interpretation_notes"]:
        lines.append(f"- {note}")
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze calibration adjudication results.")
    parser.add_argument("--judged", type=Path, default=DEFAULT_JUDGED)
    parser.add_argument("--features", type=Path, default=DEFAULT_FEATURES)
    parser.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    parser.add_argument("--out-md", type=Path, default=DEFAULT_OUT_MD)
    parser.add_argument("--out-curves", type=Path, default=DEFAULT_OUT_CURVES)
    args = parser.parse_args()

    rows = load_judged_items(args.judged)
    full_ranks = load_full_feature_ranks(args.features)
    full_n = len(full_ranks)
    # Align risk ranks against the current feature table. The calibration sample
    # stores the ranks used for sampling; a rebuilt feature table can differ by a
    # few near-tie ranks because floating point summation may vary slightly
    # across platforms. Report those mismatches, but keep the stored calibration
    # ranks for the published analysis.
    mismatches = []
    max_rank_delta = 0
    for row in rows:
        key = (row["model"], row["passage_id"])
        if key not in full_ranks:
            raise RuntimeError(f"Calibration item missing from feature table: {row['calibration_id']} {key}")
        current = full_ranks[key]["risk_rank"]
        if current != row["risk_rank"]:
            delta = abs(current - row["risk_rank"])
            max_rank_delta = max(max_rank_delta, delta)
            mismatches.append((row["calibration_id"], row["risk_rank"], current, delta))
    if mismatches:
        print(
            "Warning: stored calibration risk ranks differ from the rebuilt feature table "
            f"for {len(mismatches)} items; max rank delta={max_rank_delta}. "
            "Using stored ranks from the calibration sample."
        )

    overall = {
        "n": len(rows),
        "major": wilson(sum(row["is_major"] for row in rows), len(rows)),
        "minor": wilson(sum(row["is_minor"] for row in rows), len(rows)),
        "error": wilson(sum(row["is_error"] for row in rows), len(rows)),
    }
    curves = labeled_sample_budget_curves(rows)
    operational = operational_top_rank_estimates(rows, full_n)
    all_curves = curves + operational

    summary = {
        "metadata": {
            "created_at": datetime.now().isoformat(),
            "judged_file": display_path(args.judged),
            "feature_table": display_path(args.features),
            "labeled_items": len(rows),
            "full_corpus_translation_instances": full_n,
            "budgets": BUDGETS,
            "risk_rank_alignment": {
                "mismatch_count": len(mismatches),
                "max_rank_delta": max_rank_delta,
                "examples": [
                    {
                        "calibration_id": calibration_id,
                        "stored_rank": stored_rank,
                        "rebuilt_rank": rebuilt_rank,
                        "delta": delta,
                    }
                    for calibration_id, stored_rank, rebuilt_rank, delta in mismatches[:10]
                ],
                "note": (
                    "Published analyses use the risk ranks stored in the calibration sample. "
                    "A rebuilt feature table may reorder near ties by small rank deltas on "
                    "different platforms."
                ),
            },
        },
        "overall_panel": overall,
        "by_risk_stratum": prevalence_by_group(rows, "risk_stratum"),
        "by_candidate_model": prevalence_by_group(rows, "model"),
        "by_novelty_band": prevalence_by_group(rows, "novelty_band"),
        "stratified_full_corpus_estimates": stratified_full_corpus_estimates(rows, full_n),
        "stratum_boundary_budget_estimates": stratum_boundary_budget_estimates(rows, full_n),
        "review_budget_curves": all_curves,
        "operational_top_rank_estimates": operational,
        "metric_auc_summary": metric_auc_summary(rows),
        "interpretation_notes": [
            "The 3,000-item calibration set is deliberately stratified by risk and should not be used as a raw unweighted corpus prevalence estimate.",
            "Because all six broad risk regions are now represented, stratified weighting can estimate full-corpus prevalence and broad-boundary recall.",
            "The very-high-risk top 500 are exhaustively labeled, so the 1% full-corpus top-risk budget can be reported directly.",
            "Fine-grained review budgets inside the 1-20% high-risk region, especially 5% and 10%, remain less clean than the 1%, 20%, 40%, 60%, and 80% boundaries unless the high-risk region is sampled more finely.",
            "The labeled-sample curves are appropriate for comparing risk metrics and choosing which score to calibrate next.",
        ],
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_curves_csv(args.out_curves, all_curves)
    write_markdown(args.out_md, summary)

    print(f"Labeled items: {len(rows):,}")
    print(f"Full corpus translation instances: {full_n:,}")
    print(
        "Overall major:",
        f"{overall['major']['count']}/{overall['n']} = {fmt_pct(overall['major']['p'])}",
        f"CI {fmt_pct(overall['major']['lo'])}-{fmt_pct(overall['major']['hi'])}",
    )
    print("By stratum:")
    for stratum in STRATUM_ORDER:
        row = summary["by_risk_stratum"][stratum]
        print(
            f"  {stratum:10s} major={fmt_pct(row['major']['p'])} "
            f"({fmt_pct(row['major']['lo'])}-{fmt_pct(row['major']['hi'])}), "
            f"error={fmt_pct(row['error']['p'])}"
        )
    full_est = summary["stratified_full_corpus_estimates"]["labels"]["major"]
    print(
        "Stratified full-corpus major estimate:",
        f"{full_est['estimated_count']:.1f}/{full_n:,} = {fmt_pct(full_est['estimated_proportion'])}",
        f"approx CI {fmt_pct(full_est['ci95_lo'])}-{fmt_pct(full_est['ci95_hi'])}",
    )
    print(f"Wrote {args.out_json}")
    print(f"Wrote {args.out_md}")
    print(f"Wrote {args.out_curves}")


if __name__ == "__main__":
    main()

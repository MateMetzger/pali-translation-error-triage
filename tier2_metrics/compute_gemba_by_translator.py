#!/usr/bin/env python3
"""Analyze GEMBA detection performance by candidate translator model."""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from datetime import datetime
from pathlib import Path
from typing import Any, Callable


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_GEMBA_METRICS = PACKAGE_ROOT / "tier2_metrics" / "gemba_metrics_3000.csv"
DEFAULT_OUT_JSON = PACKAGE_ROOT / "tier2_metrics" / "gemba_by_translator_3000.json"
DEFAULT_OUT_MD = PACKAGE_ROOT / "tier2_metrics" / "gemba_by_translator_3000.md"
BUDGETS = [0.05, 0.10, 0.20]
THRESHOLDS = [50, 60, 70, 80]


def fmt_pct(value: float | None, digits: int = 1) -> str:
    if value is None:
        return "n/a"
    return f"{100 * value:.{digits}f}%"


def load_rows(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            for key in ["is_major", "is_minor", "is_error"]:
                row[key] = row[key] == "True"
            for key, value in list(row.items()):
                if (
                    key.startswith("gemba")
                    or key.startswith("score_")
                    or key.startswith("risk_")
                    or key in {"refined_tier1_score", "bt_chrf_plus_tier1"}
                ):
                    try:
                        row[key] = float(value)
                    except ValueError:
                        pass
            rows.append(row)
    return rows


def auc(rows: list[dict[str, Any]], metric: str, pos: Callable[[dict[str, Any]], bool], neg: Callable[[dict[str, Any]], bool]) -> float | None:
    positives = [row[metric] for row in rows if pos(row)]
    negatives = [row[metric] for row in rows if neg(row)]
    if not positives or not negatives:
        return None
    wins = 0.0
    for p in positives:
        for n in negatives:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return wins / (len(positives) * len(negatives))


def selected_stats(subset: list[dict[str, Any]], selected: list[dict[str, Any]]) -> dict[str, Any]:
    selected_ids = {row["calibration_id"] for row in selected}
    total_major = sum(row["is_major"] for row in subset)
    total_minor = sum(row["is_minor"] for row in subset)
    total_error = sum(row["is_error"] for row in subset)
    selected_major = sum(row["is_major"] for row in subset if row["calibration_id"] in selected_ids)
    selected_minor = sum(row["is_minor"] for row in subset if row["calibration_id"] in selected_ids)
    selected_error = sum(row["is_error"] for row in subset if row["calibration_id"] in selected_ids)
    n = len(selected_ids)
    return {
        "selected_n": n,
        "selected_share": n / len(subset) if subset else None,
        "major_caught": selected_major,
        "minor_caught": selected_minor,
        "error_caught": selected_error,
        "major_recall": selected_major / total_major if total_major else None,
        "minor_recall": selected_minor / total_minor if total_minor else None,
        "error_recall": selected_error / total_error if total_error else None,
        "major_precision": selected_major / n if n else None,
        "error_precision": selected_error / n if n else None,
    }


def within_model_budget(subset: list[dict[str, Any]], metric: str, budget: float) -> dict[str, Any]:
    n = max(1, math.ceil(budget * len(subset)))
    selected = sorted(subset, key=lambda row: row[metric], reverse=True)[:n]
    stats = selected_stats(subset, selected)
    stats.update({"metric": metric, "budget": budget})
    return stats


def global_budget_for_model(all_rows: list[dict[str, Any]], model: str, metric: str, budget: float) -> dict[str, Any]:
    n = max(1, math.ceil(budget * len(all_rows)))
    selected_global = sorted(all_rows, key=lambda row: row[metric], reverse=True)[:n]
    selected_for_model = [row for row in selected_global if row["candidate_model"] == model]
    subset = [row for row in all_rows if row["candidate_model"] == model]
    stats = selected_stats(subset, selected_for_model)
    stats.update({"metric": metric, "budget": budget, "global_selected_n": n})
    return stats


def threshold_stats(subset: list[dict[str, Any]], threshold: int) -> dict[str, Any]:
    selected = [row for row in subset if row["gemba_min_score"] <= threshold]
    stats = selected_stats(subset, selected)
    stats.update({"threshold": threshold})
    return stats


def group_means(subset: list[dict[str, Any]]) -> dict[str, Any]:
    out = {}
    for label, pred in [
        ("major", lambda row: row["is_major"]),
        ("minor", lambda row: row["is_minor"]),
        ("valid", lambda row: not row["is_error"]),
    ]:
        group = [row for row in subset if pred(row)]
        out[label] = {
            "n": len(group),
            "mean_gemba_score": statistics.fmean(row["gemba_mean_score"] for row in group) if group else None,
            "mean_min_score": statistics.fmean(row["gemba_min_score"] for row in group) if group else None,
            "mean_score_range": statistics.fmean(row["gemba_score_range"] for row in group) if group else None,
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze GEMBA by candidate translator model.")
    parser.add_argument("--gemba-metrics", type=Path, default=DEFAULT_GEMBA_METRICS)
    parser.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    parser.add_argument("--out-md", type=Path, default=DEFAULT_OUT_MD)
    args = parser.parse_args()

    rows = load_rows(args.gemba_metrics)
    models = sorted({row["candidate_model"] for row in rows})
    metrics = ["gemba_mean_risk", "gemba_min_score_risk", "gemba_score_range"]
    summary: dict[str, Any] = {
        "metadata": {
            "created_at": datetime.now().isoformat(),
            "input": str(args.gemba_metrics),
            "records": len(rows),
        },
        "models": {},
    }

    for model in models:
        subset = [row for row in rows if row["candidate_model"] == model]
        model_summary = {
            "n": len(subset),
            "label_counts": {
                "major": sum(row["is_major"] for row in subset),
                "minor": sum(row["is_minor"] for row in subset),
                "valid": sum(not row["is_error"] for row in subset),
                "error_total": sum(row["is_error"] for row in subset),
            },
            "group_means": group_means(subset),
            "auc": {
                metric: {
                    "major_vs_nonmajor": auc(subset, metric, lambda row: row["is_major"], lambda row: not row["is_major"]),
                    "error_vs_valid": auc(subset, metric, lambda row: row["is_error"], lambda row: not row["is_error"]),
                    "major_vs_valid": auc(subset, metric, lambda row: row["is_major"], lambda row: not row["is_error"]),
                    "major_vs_minor": auc(subset, metric, lambda row: row["is_major"], lambda row: row["is_minor"]),
                }
                for metric in metrics
            },
            "within_model_budget": [
                within_model_budget(subset, "gemba_mean_risk", budget)
                for budget in BUDGETS
            ],
            "global_budget": [
                global_budget_for_model(rows, model, "gemba_mean_risk", budget)
                for budget in BUDGETS
            ],
            "low_score_thresholds": [threshold_stats(subset, threshold) for threshold in THRESHOLDS],
        }
        summary["models"][model] = model_summary

    args.out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    lines = ["# GEMBA Detection by Candidate Translator", ""]
    lines.append("All budget curves use `gemba_mean_risk = 100 - mean_score` unless otherwise noted.")
    lines.append("")
    lines.append("## Label Distribution")
    lines.append("")
    lines.append("| Candidate translator | n | Major | Minor | Valid | Any error |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for model in models:
        counts = summary["models"][model]["label_counts"]
        lines.append(
            f"| {model} | {summary['models'][model]['n']} | {counts['major']} | {counts['minor']} | "
            f"{counts['valid']} | {counts['error_total']} |"
        )
    lines.append("")
    lines.append("## Mean GEMBA Scores by Label")
    lines.append("")
    lines.append("| Candidate translator | Label | n | Mean score | Mean min score | Mean range |")
    lines.append("|---|---|---:|---:|---:|---:|")
    for model in models:
        for label in ["major", "minor", "valid"]:
            row = summary["models"][model]["group_means"][label]
            lines.append(
                f"| {model} | {label} | {row['n']} | {row['mean_gemba_score']:.1f} | "
                f"{row['mean_min_score']:.1f} | {row['mean_score_range']:.1f} |"
            )
    lines.append("")
    lines.append("## AUC by Translator")
    lines.append("")
    lines.append("| Candidate translator | Metric | Major vs non-major | Major vs valid | Error vs valid | Major vs minor |")
    lines.append("|---|---|---:|---:|---:|---:|")
    for model in models:
        for metric in metrics:
            row = summary["models"][model]["auc"][metric]
            lines.append(
                f"| {model} | {metric} | {row['major_vs_nonmajor']:.3f} | "
                f"{row['major_vs_valid']:.3f} | {row['error_vs_valid']:.3f} | {row['major_vs_minor']:.3f} |"
            )
    lines.append("")
    lines.append("## Within-Translator Review Budgets")
    lines.append("")
    lines.append("Here each translator gets its own top 5%, 10%, or 20% review budget.")
    lines.append("")
    lines.append("| Candidate translator | Budget | Selected | Major recall | Minor recall | Any-error recall | Major precision | Any-error precision |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for model in models:
        for row in summary["models"][model]["within_model_budget"]:
            lines.append(
                f"| {model} | {fmt_pct(row['budget'], 0)} | {row['selected_n']} | "
                f"{fmt_pct(row['major_recall'])} | {fmt_pct(row['minor_recall'])} | {fmt_pct(row['error_recall'])} | "
                f"{fmt_pct(row['major_precision'])} | {fmt_pct(row['error_precision'])} |"
            )
    lines.append("")
    lines.append("## Global Review Budgets")
    lines.append("")
    lines.append("Here a single global GEMBA ranking is used across all translator models; rows show what happens to each translator inside that global review set.")
    lines.append("")
    lines.append("| Candidate translator | Global budget | Selected from model | Major recall | Any-error recall | Major precision | Any-error precision |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for model in models:
        for row in summary["models"][model]["global_budget"]:
            lines.append(
                f"| {model} | {fmt_pct(row['budget'], 0)} | {row['selected_n']} | "
                f"{fmt_pct(row['major_recall'])} | {fmt_pct(row['error_recall'])} | "
                f"{fmt_pct(row['major_precision'])} | {fmt_pct(row['error_precision'])} |"
            )
    lines.append("")
    lines.append("## Single-Low-Score Thresholds")
    lines.append("")
    lines.append("| Candidate translator | Rule | Selected | Major recall | Any-error recall | Major precision | Any-error precision |")
    lines.append("|---|---|---:|---:|---:|---:|---:|")
    for model in models:
        for row in summary["models"][model]["low_score_thresholds"]:
            lines.append(
                f"| {model} | any score <= {row['threshold']} | {row['selected_n']} ({fmt_pct(row['selected_share'])}) | "
                f"{fmt_pct(row['major_recall'])} | {fmt_pct(row['error_recall'])} | "
                f"{fmt_pct(row['major_precision'])} | {fmt_pct(row['error_precision'])} |"
            )
    lines.append("")
    lines.append("## Interpretation")
    lines.append("")
    lines.append("- GEMBA separates major errors from valid translations strongly for all three candidate translators.")
    lines.append("- The score scale and recall/precision curve should be read separately by translator, because scorer panels can use the 0-100 scale differently.")
    lines.append("- Within-translator budgets show whether the detector works for each model family under equal review effort.")
    lines.append("- Global budgets show how a single shared triage queue allocates review effort across translator models.")
    lines.append("- DeepSeek has the smallest number of major-error positives, so its percentages are less stable.")
    args.out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"Records: {len(rows):,}")
    for model in models:
        counts = summary["models"][model]["label_counts"]
        auc_mean = summary["models"][model]["auc"]["gemba_mean_risk"]["major_vs_nonmajor"]
        print(
            f"{model}: n={summary['models'][model]['n']} major={counts['major']} minor={counts['minor']} "
            f"valid={counts['valid']} gemba_mean_major_auc={auc_mean:.3f}"
        )
    print(f"Wrote {args.out_md}")
    print(f"Wrote {args.out_json}")


if __name__ == "__main__":
    main()

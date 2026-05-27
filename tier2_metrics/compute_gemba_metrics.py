#!/usr/bin/env python3
"""Analyze no-reference GEMBA scores over the 3,000-item calibration set."""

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
DEFAULT_JUDGED = PACKAGE_ROOT / "calibration_set" / "judge_outputs" / "calibration_sample_3000_judged.json"
DEFAULT_GEMBA = Path(__file__).resolve().parent / "gemba" / "calibration_3000_gemba_noref_scores.json"
DEFAULT_BT_CSV = Path(__file__).resolve().parent / "backtranslation_metrics_3000.csv"
DEFAULT_OUT_CSV = Path(__file__).resolve().parent / "gemba_metrics_3000.csv"
DEFAULT_OUT_JSON = Path(__file__).resolve().parent / "gemba_metrics_3000.json"
DEFAULT_OUT_MD = Path(__file__).resolve().parent / "gemba_metrics_3000.md"

BUDGETS = [0.01, 0.05, 0.10, 0.20]
LOW_SCORE_THRESHOLDS = [20, 40, 50, 60, 70, 80]
RANGE_THRESHOLDS = [10, 20, 30, 40, 50]


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def fmt_pct(value: float | None, digits: int = 1) -> str:
    if value is None:
        return "n/a"
    return f"{100 * value:.{digits}f}%"


def zscores(records: list[dict[str, Any]], source_key: str, target_key: str) -> None:
    values = [float(record[source_key]) for record in records]
    mean = statistics.fmean(values)
    std = statistics.stdev(values)
    for record in records:
        record[target_key] = (float(record[source_key]) - mean) / std if std else 0.0


def auc_pairwise(records: list[dict[str, Any]], metric: str, positive_key: str, negative_filter: Callable[[dict[str, Any]], bool]) -> float | None:
    positives = [float(record[metric]) for record in records if record[positive_key]]
    negatives = [float(record[metric]) for record in records if negative_filter(record)]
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


def metric_summary(records: list[dict[str, Any]], metrics: list[str]) -> dict[str, Any]:
    out = {}
    for metric in metrics:
        out[metric] = {
            "major_vs_nonmajor_auc": auc_pairwise(records, metric, "is_major", lambda row: not row["is_major"]),
            "error_vs_valid_auc": auc_pairwise(records, metric, "is_error", lambda row: not row["is_error"]),
            "major_vs_valid_auc": auc_pairwise(records, metric, "is_major", lambda row: not row["is_error"]),
            "major_vs_minor_auc": auc_pairwise(records, metric, "is_major", lambda row: row["is_minor"]),
        }
    return out


def top_selected_ids(records: list[dict[str, Any]], metric: str, budget: float) -> set[str]:
    n = max(1, math.ceil(budget * len(records)))
    ranked = sorted(records, key=lambda row: float(row[metric]), reverse=True)
    return {row["calibration_id"] for row in ranked[:n]}


def budget_curve(records: list[dict[str, Any]], metric: str, budget: float) -> dict[str, Any]:
    selected = top_selected_ids(records, metric, budget)
    reviewed = len(selected)
    caught_major = sum(record["is_major"] for record in records if record["calibration_id"] in selected)
    caught_minor = sum(record["is_minor"] for record in records if record["calibration_id"] in selected)
    caught_error = sum(record["is_error"] for record in records if record["calibration_id"] in selected)
    total_major = sum(record["is_major"] for record in records)
    total_minor = sum(record["is_minor"] for record in records)
    total_error = sum(record["is_error"] for record in records)
    return {
        "metric": metric,
        "budget": budget,
        "reviewed_n": reviewed,
        "major_caught": caught_major,
        "minor_caught": caught_minor,
        "error_caught": caught_error,
        "major_recall_labeled": caught_major / total_major if total_major else None,
        "minor_recall_labeled": caught_minor / total_minor if total_minor else None,
        "error_recall_labeled": caught_error / total_error if total_error else None,
        "major_precision_labeled": caught_major / reviewed if reviewed else None,
        "error_precision_labeled": caught_error / reviewed if reviewed else None,
    }


def threshold_table(records: list[dict[str, Any]], predicate_name: str, predicate: Callable[[dict[str, Any]], bool]) -> dict[str, Any]:
    selected = [record for record in records if predicate(record)]
    selected_n = len(selected)
    major = sum(record["is_major"] for record in selected)
    minor = sum(record["is_minor"] for record in selected)
    error = sum(record["is_error"] for record in selected)
    total_major = sum(record["is_major"] for record in records)
    total_minor = sum(record["is_minor"] for record in records)
    total_error = sum(record["is_error"] for record in records)
    return {
        "predicate": predicate_name,
        "selected_n": selected_n,
        "selected_share": selected_n / len(records) if records else None,
        "major_count": major,
        "minor_count": minor,
        "error_count": error,
        "major_precision": major / selected_n if selected_n else None,
        "error_precision": error / selected_n if selected_n else None,
        "major_recall": major / total_major if total_major else None,
        "minor_recall": minor / total_minor if total_minor else None,
        "error_recall": error / total_error if total_error else None,
    }


def overlap_analysis(records: list[dict[str, Any]], metric_a: str, metric_b: str, budget: float) -> dict[str, Any]:
    a = top_selected_ids(records, metric_a, budget)
    b = top_selected_ids(records, metric_b, budget)
    major_ids = {record["calibration_id"] for record in records if record["is_major"]}
    error_ids = {record["calibration_id"] for record in records if record["is_error"]}
    a_major = a & major_ids
    b_major = b & major_ids
    union_major = a_major | b_major
    union_all = a | b
    return {
        "metric_a": metric_a,
        "metric_b": metric_b,
        "budget": budget,
        "a_major_caught": len(a_major),
        "b_major_caught": len(b_major),
        "overlap_major": len(a_major & b_major),
        "a_unique_major": len(a_major - b_major),
        "b_unique_major": len(b_major - a_major),
        "union_major": len(union_major),
        "total_major_labeled": len(major_ids),
        "union_major_recall_labeled": len(union_major) / len(major_ids) if major_ids else None,
        "union_selected_n": len(union_all),
        "union_error_precision": len(union_all & error_ids) / len(union_all) if union_all else None,
        "union_major_precision": len(union_all & major_ids) / len(union_all) if union_all else None,
    }


def load_bt_rows(path: Path) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    rows = {}
    with path.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows[row["calibration_id"]] = {
                "refined_tier1_score": float(row["refined_tier1_score"]),
                "bt_chrf_risk": float(row["bt_chrf_risk"]),
                "bt_char5_weighted_jaccard_risk": float(row["bt_char5_weighted_jaccard_risk"]),
                "bt_chrf_plus_tier1": float(row["bt_chrf_plus_tier1"]),
            }
    return rows


def load_records(args: argparse.Namespace) -> list[dict[str, Any]]:
    judged = {item["calibration_id"]: item for item in read_json(args.judged)["items"]}
    bt_by_id = load_bt_rows(args.backtranslation_metrics)
    gemba = read_json(args.gemba)
    records = []
    for item in gemba["items"]:
        judged_item = judged[item["calibration_id"]]
        panel = judged_item["panel_adjudication"]
        scores = {model: int(score) for model, score in item["gemba_scores"].items()}
        score_values = list(scores.values())
        sorted_scores = sorted(score_values)
        record = {
            "calibration_id": item["calibration_id"],
            "passage_id": item["passage_id"],
            "candidate_model": item["candidate_model"],
            "risk_stratum": item["risk_stratum"],
            "novelty_band": item["novelty_band"],
            "is_major": bool(panel["is_major_error"]),
            "is_minor": bool(panel["is_error"]) and panel["panel_severity"] == "MINOR",
            "is_error": bool(panel["is_error"]),
            "panel_primary_label": panel["panel_primary_label"],
            "panel_severity": panel["panel_severity"],
            "gemba_mean_score": statistics.fmean(score_values),
            "gemba_median_score": statistics.median(score_values),
            "gemba_min_score": min(score_values),
            "gemba_max_score": max(score_values),
            "gemba_score_range": max(score_values) - min(score_values),
            "gemba_score_std": statistics.pstdev(score_values),
            "gemba_lower_two_mean_score": statistics.fmean(sorted_scores[:2]),
            "gemba_mean_risk": 100.0 - statistics.fmean(score_values),
            "gemba_median_risk": 100.0 - statistics.median(score_values),
            "gemba_min_score_risk": 100.0 - min(score_values),
            "gemba_max_score_risk": 100.0 - max(score_values),
            "gemba_lower_two_mean_risk": 100.0 - statistics.fmean(sorted_scores[:2]),
            "gemba_low_count_le_20": sum(score <= 20 for score in score_values),
            "gemba_low_count_le_40": sum(score <= 40 for score in score_values),
            "gemba_low_count_le_50": sum(score <= 50 for score in score_values),
            "gemba_low_count_le_60": sum(score <= 60 for score in score_values),
            "gemba_low_count_le_70": sum(score <= 70 for score in score_values),
            "gemba_low_count_le_80": sum(score <= 80 for score in score_values),
        }
        for scorer, score in scores.items():
            short = scorer.split("/")[0].replace("-", "_").replace(".", "_")
            record[f"score_{short}"] = score
            record[f"risk_{short}"] = 100 - score
        if item["calibration_id"] in bt_by_id:
            record.update(bt_by_id[item["calibration_id"]])
        records.append(record)

    for key in [
        "gemba_mean_risk",
        "gemba_min_score_risk",
        "gemba_lower_two_mean_risk",
        "gemba_score_range",
        "gemba_score_std",
        "refined_tier1_score",
        "bt_chrf_risk",
        "bt_char5_weighted_jaccard_risk",
    ]:
        if key in records[0]:
            zscores(records, key, f"z_{key}")

    for record in records:
        record["gemba_mean_plus_tier1"] = record["z_gemba_mean_risk"] + record["z_refined_tier1_score"]
        record["gemba_min_plus_tier1"] = record["z_gemba_min_score_risk"] + record["z_refined_tier1_score"]
        record["gemba_lower2_plus_tier1"] = record["z_gemba_lower_two_mean_risk"] + record["z_refined_tier1_score"]
        record["gemba_mean_plus_bt_chrf"] = record["z_gemba_mean_risk"] + record["z_bt_chrf_risk"]
        record["gemba_mean_plus_bt_chrf_plus_tier1"] = (
            record["z_gemba_mean_risk"] + record["z_bt_chrf_risk"] + record["z_refined_tier1_score"]
        )
        record["gemba_min_plus_bt_chrf_plus_tier1"] = (
            record["z_gemba_min_score_risk"] + record["z_bt_chrf_risk"] + record["z_refined_tier1_score"]
        )
    return records


def write_csv(path: Path, records: list[dict[str, Any]]) -> None:
    fields = list(records[0].keys())
    seen = set(fields)
    for record in records[1:]:
        for key in record:
            if key not in seen:
                fields.append(key)
                seen.add(key)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)


def write_markdown(path: Path, summary: dict[str, Any]) -> None:
    lines = ["# GEMBA No-Reference Metrics: 3,000 Calibration Items", ""]
    scorers = summary.get("metadata", {}).get("scorer_models") or []
    if scorers:
        lines.append(f"Scores were produced by: {', '.join(scorers)}.")
    else:
        lines.append("Scores were produced by the scorer models recorded in the input GEMBA file.")
    lines.append("Higher risk features mean lower GEMBA quality or greater scorer disagreement.")
    lines.append("")

    lines.append("## AUC Summary")
    lines.append("")
    lines.append("| Metric | Major vs non-major | Error vs valid | Major vs valid | Major vs minor |")
    lines.append("|---|---:|---:|---:|---:|")
    for metric, row in sorted(summary["metric_auc"].items(), key=lambda item: item[1]["major_vs_nonmajor_auc"] or 0, reverse=True):
        lines.append(
            f"| {metric} | {row['major_vs_nonmajor_auc']:.3f} | {row['error_vs_valid_auc']:.3f} | "
            f"{row['major_vs_valid_auc']:.3f} | {row['major_vs_minor_auc']:.3f} |"
        )

    lines.append("")
    lines.append("## Budget Curves")
    lines.append("")
    lines.append("| Metric | Budget | Major recall | Minor recall | Any-error recall | Major precision | Any-error precision |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    keep_metrics = {
        "gemba_mean_risk",
        "gemba_min_score_risk",
        "gemba_lower_two_mean_risk",
        "gemba_score_range",
        "gemba_mean_plus_tier1",
        "gemba_min_plus_tier1",
        "gemba_mean_plus_bt_chrf_plus_tier1",
        "refined_tier1_score",
        "bt_chrf_plus_tier1",
    }
    for row in summary["budget_curves"]:
        if row["metric"] not in keep_metrics or row["budget"] not in {0.05, 0.10, 0.20}:
            continue
        lines.append(
            f"| {row['metric']} | {fmt_pct(row['budget'], 0)} | {fmt_pct(row['major_recall_labeled'])} | "
            f"{fmt_pct(row['minor_recall_labeled'])} | {fmt_pct(row['error_recall_labeled'])} | "
            f"{fmt_pct(row['major_precision_labeled'])} | {fmt_pct(row['error_precision_labeled'])} |"
        )

    lines.append("")
    lines.append("## One Low Score Thresholds")
    lines.append("")
    lines.append("| Rule | Selected | Major precision | Any-error precision | Major recall | Any-error recall |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for row in summary["low_score_thresholds"]:
        lines.append(
            f"| {row['predicate']} | {row['selected_n']} ({fmt_pct(row['selected_share'])}) | "
            f"{fmt_pct(row['major_precision'])} | {fmt_pct(row['error_precision'])} | "
            f"{fmt_pct(row['major_recall'])} | {fmt_pct(row['error_recall'])} |"
        )

    lines.append("")
    lines.append("## Dissent Thresholds")
    lines.append("")
    lines.append("| Rule | Selected | Major precision | Any-error precision | Major recall | Any-error recall |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for row in summary["dissent_thresholds"]:
        lines.append(
            f"| {row['predicate']} | {row['selected_n']} ({fmt_pct(row['selected_share'])}) | "
            f"{fmt_pct(row['major_precision'])} | {fmt_pct(row['error_precision'])} | "
            f"{fmt_pct(row['major_recall'])} | {fmt_pct(row['error_recall'])} |"
        )

    lines.append("")
    lines.append("## Overlap At 20% Budget")
    lines.append("")
    lines.append("| Baseline | Comparator | Baseline major | Comparator major | Overlap | Comparator-unique | Union major recall |")
    lines.append("|---|---|---:|---:|---:|---:|---:|")
    for row in summary["overlap_20pct"]:
        lines.append(
            f"| {row['metric_a']} | {row['metric_b']} | {row['a_major_caught']} | {row['b_major_caught']} | "
            f"{row['overlap_major']} | {row['b_unique_major']} | {fmt_pct(row['union_major_recall_labeled'])} |"
        )

    lines.append("")
    lines.append("## Initial Interpretation")
    lines.append("")
    lines.append("- GEMBA mean risk is the strongest simple GEMBA feature. The single-lowest score is also useful, but weaker than the mean in this run.")
    lines.append("- Pure dissent/range is much weaker than low-score features. Disagreement alone should not be treated as an error flag.")
    lines.append("- A single low GEMBA score can be a useful warning, but threshold choice matters: strict thresholds are precise but miss most errors.")
    lines.append("- Combining GEMBA with Tier 1 improves ranking more than combining backtranslation with Tier 1 did.")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze GEMBA no-reference scores over the calibration set.")
    parser.add_argument("--judged", type=Path, default=DEFAULT_JUDGED)
    parser.add_argument("--gemba", type=Path, default=DEFAULT_GEMBA)
    parser.add_argument("--backtranslation-metrics", type=Path, default=DEFAULT_BT_CSV)
    parser.add_argument("--out-csv", type=Path, default=DEFAULT_OUT_CSV)
    parser.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    parser.add_argument("--out-md", type=Path, default=DEFAULT_OUT_MD)
    args = parser.parse_args()

    records = load_records(args)
    gemba_metadata = read_json(args.gemba).get("metadata", {})
    scorer_models = (
        gemba_metadata.get("scorer_models_requested")
        or list((gemba_metadata.get("peer_scorer_models") or {}).values())
        or []
    )
    metrics = [
        "gemba_mean_risk",
        "gemba_median_risk",
        "gemba_min_score_risk",
        "gemba_max_score_risk",
        "gemba_lower_two_mean_risk",
        "gemba_score_range",
        "gemba_score_std",
        "gemba_low_count_le_20",
        "gemba_low_count_le_40",
        "gemba_low_count_le_50",
        "gemba_low_count_le_60",
        "gemba_low_count_le_70",
        "gemba_low_count_le_80",
        "refined_tier1_score",
        "bt_chrf_risk",
        "bt_chrf_plus_tier1",
        "gemba_mean_plus_tier1",
        "gemba_min_plus_tier1",
        "gemba_lower2_plus_tier1",
        "gemba_mean_plus_bt_chrf",
        "gemba_mean_plus_bt_chrf_plus_tier1",
        "gemba_min_plus_bt_chrf_plus_tier1",
    ]
    metric_auc = metric_summary(records, metrics)
    budget_curves = [budget_curve(records, metric, budget) for metric in metrics for budget in BUDGETS]
    low_score_thresholds = [
        threshold_table(records, f"any GEMBA score <= {threshold}", lambda row, t=threshold: row["gemba_min_score"] <= t)
        for threshold in LOW_SCORE_THRESHOLDS
    ]
    dissent_thresholds = [
        threshold_table(records, f"GEMBA score range >= {threshold}", lambda row, t=threshold: row["gemba_score_range"] >= t)
        for threshold in RANGE_THRESHOLDS
    ]
    overlap_pairs = [
        ("refined_tier1_score", "gemba_mean_risk"),
        ("refined_tier1_score", "gemba_min_score_risk"),
        ("refined_tier1_score", "gemba_mean_plus_tier1"),
        ("bt_chrf_plus_tier1", "gemba_mean_plus_tier1"),
        ("bt_chrf_plus_tier1", "gemba_mean_plus_bt_chrf_plus_tier1"),
    ]
    overlaps = [overlap_analysis(records, a, b, 0.20) for a, b in overlap_pairs]

    group_means = {}
    for label, predicate in [
        ("major", lambda row: row["is_major"]),
        ("minor", lambda row: row["is_minor"]),
        ("valid", lambda row: not row["is_error"]),
    ]:
        subset = [row for row in records if predicate(row)]
        group_means[label] = {
            "n": len(subset),
            "mean_score": statistics.fmean(row["gemba_mean_score"] for row in subset),
            "min_score": statistics.fmean(row["gemba_min_score"] for row in subset),
            "score_range": statistics.fmean(row["gemba_score_range"] for row in subset),
            "score_std": statistics.fmean(row["gemba_score_std"] for row in subset),
        }

    summary = {
        "metadata": {
            "created_at": datetime.now().isoformat(),
            "records": len(records),
            "judged": str(args.judged),
            "gemba": str(args.gemba),
            "backtranslation_metrics": str(args.backtranslation_metrics),
            "scorer_models": scorer_models,
            "note": "Budget curves are labeled-sample curves because GEMBA scores currently exist only for calibration items.",
        },
        "label_counts": {
            "major": sum(row["is_major"] for row in records),
            "minor": sum(row["is_minor"] for row in records),
            "valid": sum(not row["is_error"] for row in records),
            "error_total": sum(row["is_error"] for row in records),
        },
        "group_means": group_means,
        "metric_auc": metric_auc,
        "budget_curves": budget_curves,
        "low_score_thresholds": low_score_thresholds,
        "dissent_thresholds": dissent_thresholds,
        "overlap_20pct": overlaps,
    }
    args.out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_csv(args.out_csv, records)
    write_markdown(args.out_md, summary)

    print(f"Records: {len(records):,}")
    print(f"Labels: {summary['label_counts']}")
    print("Top metrics by major-vs-nonmajor AUC:")
    for metric, row in sorted(metric_auc.items(), key=lambda item: item[1]["major_vs_nonmajor_auc"] or 0, reverse=True)[:10]:
        print(
            f"  {metric:40s} major_auc={row['major_vs_nonmajor_auc']:.3f} "
            f"major_vs_valid={row['major_vs_valid_auc']:.3f}"
        )
    print("\n20% labeled-sample budget:")
    rows_20 = [row for row in budget_curves if abs(row["budget"] - 0.20) < 1e-9]
    for row in sorted(rows_20, key=lambda r: r["major_recall_labeled"] or 0, reverse=True)[:10]:
        print(
            f"  {row['metric']:40s} major_recall={fmt_pct(row['major_recall_labeled'])} "
            f"major_precision={fmt_pct(row['major_precision_labeled'])} "
            f"error_recall={fmt_pct(row['error_recall_labeled'])}"
        )
    print(f"Wrote {args.out_md}")
    print(f"Wrote {args.out_json}")
    print(f"Wrote {args.out_csv}")


if __name__ == "__main__":
    main()

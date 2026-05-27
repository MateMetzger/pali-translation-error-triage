#!/usr/bin/env python3
"""Analyze interaction between source novelty and GEMBA risk."""

from __future__ import annotations

import argparse
import json
import math
import statistics
from datetime import datetime
from pathlib import Path
from typing import Any, Callable


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_JUDGED = PACKAGE_ROOT / "calibration_set" / "judge_outputs" / "calibration_sample_3000_judged.json"
DEFAULT_GEMBA = PACKAGE_ROOT / "tier2_metrics" / "gemba" / "calibration_3000_gemba_noref_scores.json"
DEFAULT_OUT_JSON = PACKAGE_ROOT / "tier2_metrics" / "gemba_novelty_interaction_3000.json"
DEFAULT_OUT_MD = PACKAGE_ROOT / "tier2_metrics" / "gemba_novelty_interaction_3000.md"


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def fmt_pct(value: float | None, digits: int = 1) -> str:
    if value is None:
        return "n/a"
    return f"{100 * value:.{digits}f}%"


def corr(xs: list[float], ys: list[float]) -> float:
    mx = statistics.fmean(xs)
    my = statistics.fmean(ys)
    sx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    sy = math.sqrt(sum((y - my) ** 2 for y in ys))
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / (sx * sy) if sx and sy else 0.0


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


def zscore(rows: list[dict[str, Any]], key: str, out_key: str) -> None:
    values = [float(row[key]) for row in rows]
    mean = statistics.fmean(values)
    sd = statistics.stdev(values)
    for row in rows:
        row[out_key] = (float(row[key]) - mean) / sd if sd else 0.0


def top_ids(rows: list[dict[str, Any]], metric: str, budget: float) -> set[str]:
    n = max(1, math.ceil(budget * len(rows)))
    return {row["calibration_id"] for row in sorted(rows, key=lambda row: row[metric], reverse=True)[:n]}


def budget_stats(rows: list[dict[str, Any]], metric: str, budget: float) -> dict[str, Any]:
    selected = top_ids(rows, metric, budget)
    major_ids = {row["calibration_id"] for row in rows if row["is_major"]}
    error_ids = {row["calibration_id"] for row in rows if row["is_error"]}
    return {
        "metric": metric,
        "budget": budget,
        "selected_n": len(selected),
        "major_caught": len(selected & major_ids),
        "error_caught": len(selected & error_ids),
        "major_recall": len(selected & major_ids) / len(major_ids),
        "major_precision": len(selected & major_ids) / len(selected),
        "error_recall": len(selected & error_ids) / len(error_ids),
        "error_precision": len(selected & error_ids) / len(selected),
    }


def subset_mean(rows: list[dict[str, Any]], key: str) -> float | None:
    return statistics.fmean(row[key] for row in rows) if rows else None


def load_rows(args: argparse.Namespace) -> list[dict[str, Any]]:
    judged = {item["calibration_id"]: item for item in read_json(args.judged)["items"]}
    gemba = {item["calibration_id"]: item for item in read_json(args.gemba)["items"]}
    rows = []
    for calibration_id, item in judged.items():
        scores = list(gemba[calibration_id]["gemba_scores"].values())
        panel = item["panel_adjudication"]
        features = item["features"]
        rows.append(
            {
                "calibration_id": calibration_id,
                "passage_id": item["passage_id"],
                "model": item["model"],
                "risk_stratum": item["risk_stratum"],
                "novelty_band": item["novelty_band"],
                "source_novelty_index": float(features["source_novelty_index"]),
                "is_error": bool(panel["is_error"]),
                "is_major": bool(panel["is_major_error"]),
                "is_minor": bool(panel["is_error"]) and panel["panel_severity"] == "MINOR",
                "gemba_mean_score": statistics.fmean(scores),
                "gemba_mean_risk": 100.0 - statistics.fmean(scores),
                "gemba_min_score": min(scores),
                "gemba_min_risk": 100.0 - min(scores),
                "gemba_score_range": max(scores) - min(scores),
                "gemba_score_std": statistics.pstdev(scores),
            }
        )
    zscore(rows, "source_novelty_index", "z_novelty")
    zscore(rows, "gemba_mean_risk", "z_gemba_mean_risk")
    zscore(rows, "gemba_min_risk", "z_gemba_min_risk")
    for row in rows:
        row["gemba_mean_plus_novelty_equal"] = row["z_gemba_mean_risk"] + row["z_novelty"]
        row["gemba_mean_09_novelty_01"] = 0.9 * row["z_gemba_mean_risk"] + 0.1 * row["z_novelty"]
        row["gemba_mean_07_novelty_03"] = 0.7 * row["z_gemba_mean_risk"] + 0.3 * row["z_novelty"]
        row["gemba_min_plus_novelty_equal"] = row["z_gemba_min_risk"] + row["z_novelty"]
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze source novelty and GEMBA interaction.")
    parser.add_argument("--judged", type=Path, default=DEFAULT_JUDGED)
    parser.add_argument("--gemba", type=Path, default=DEFAULT_GEMBA)
    parser.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    parser.add_argument("--out-md", type=Path, default=DEFAULT_OUT_MD)
    args = parser.parse_args()

    rows = load_rows(args)
    correlations = {
        key: corr([row["source_novelty_index"] for row in rows], [row[key] for row in rows])
        for key in [
            "gemba_mean_risk",
            "gemba_min_risk",
            "gemba_score_range",
            "gemba_score_std",
            "gemba_mean_score",
            "gemba_min_score",
        ]
    }
    metrics = [
        "source_novelty_index",
        "gemba_mean_risk",
        "gemba_min_risk",
        "gemba_score_range",
        "gemba_mean_plus_novelty_equal",
        "gemba_mean_09_novelty_01",
        "gemba_mean_07_novelty_03",
        "gemba_min_plus_novelty_equal",
    ]
    aucs = {
        metric: {
            "major_vs_nonmajor": auc(rows, metric, lambda row: row["is_major"], lambda row: not row["is_major"]),
            "major_vs_valid": auc(rows, metric, lambda row: row["is_major"], lambda row: not row["is_error"]),
            "error_vs_valid": auc(rows, metric, lambda row: row["is_error"], lambda row: not row["is_error"]),
        }
        for metric in metrics
    }
    by_band = {}
    for band in ["low", "middle", "high"]:
        subset = [row for row in rows if row["novelty_band"] == band]
        band_summary = {
            "n": len(subset),
            "major": sum(row["is_major"] for row in subset),
            "minor": sum(row["is_minor"] for row in subset),
            "valid": sum(not row["is_error"] for row in subset),
            "auc": {
                metric: auc(subset, metric, lambda row: row["is_major"], lambda row: not row["is_major"])
                for metric in ["gemba_mean_risk", "gemba_min_risk", "gemba_score_range", "source_novelty_index"]
            },
            "groups": {},
        }
        for label, predicate in [
            ("major", lambda row: row["is_major"]),
            ("minor", lambda row: row["is_minor"]),
            ("valid", lambda row: not row["is_error"]),
        ]:
            group = [row for row in subset if predicate(row)]
            band_summary["groups"][label] = {
                "n": len(group),
                "mean_gemba_score": subset_mean(group, "gemba_mean_score"),
                "mean_min_score": subset_mean(group, "gemba_min_score"),
                "mean_score_range": subset_mean(group, "gemba_score_range"),
                "mean_novelty": subset_mean(group, "source_novelty_index"),
            }
        by_band[band] = band_summary

    budget_comparison = [
        budget_stats(rows, metric, budget)
        for budget in [0.01, 0.05, 0.10, 0.20]
        for metric in [
            "source_novelty_index",
            "gemba_mean_risk",
            "gemba_min_risk",
            "gemba_mean_plus_novelty_equal",
            "gemba_mean_09_novelty_01",
        ]
    ]

    overlap = []
    major_ids = {row["calibration_id"] for row in rows if row["is_major"]}
    for budget in [0.05, 0.10, 0.20]:
        gemba_ids = top_ids(rows, "gemba_mean_risk", budget)
        novelty_ids = top_ids(rows, "source_novelty_index", budget)
        combo_ids = top_ids(rows, "gemba_mean_plus_novelty_equal", budget)
        overlap.append(
            {
                "budget": budget,
                "gemba_major": len(gemba_ids & major_ids),
                "novelty_major": len(novelty_ids & major_ids),
                "overlap_major": len(gemba_ids & novelty_ids & major_ids),
                "novelty_unique_over_gemba": len((novelty_ids - gemba_ids) & major_ids),
                "gemba_unique_over_novelty": len((gemba_ids - novelty_ids) & major_ids),
                "union_major_recall": len((gemba_ids | novelty_ids) & major_ids) / len(major_ids),
                "combo_major": len(combo_ids & major_ids),
            }
        )

    miss_profile = {}
    for budget in [0.05, 0.10, 0.20]:
        gemba_ids = top_ids(rows, "gemba_mean_risk", budget)
        missed = [row for row in rows if row["is_major"] and row["calibration_id"] not in gemba_ids]
        caught = [row for row in rows if row["is_major"] and row["calibration_id"] in gemba_ids]
        miss_profile[str(budget)] = {
            "missed_n": len(missed),
            "caught_n": len(caught),
            "missed_mean_novelty": subset_mean(missed, "source_novelty_index"),
            "caught_mean_novelty": subset_mean(caught, "source_novelty_index"),
            "missed_high_novelty_share": sum(row["novelty_band"] == "high" for row in missed) / len(missed) if missed else None,
            "caught_high_novelty_share": sum(row["novelty_band"] == "high" for row in caught) / len(caught) if caught else None,
            "missed_mean_gemba_score": subset_mean(missed, "gemba_mean_score"),
            "caught_mean_gemba_score": subset_mean(caught, "gemba_mean_score"),
            "missed_mean_range": subset_mean(missed, "gemba_score_range"),
            "caught_mean_range": subset_mean(caught, "gemba_score_range"),
        }

    low_score_by_band = []
    for band in ["low", "middle", "high"]:
        subset = [row for row in rows if row["novelty_band"] == band]
        band_major = sum(row["is_major"] for row in subset)
        for threshold in [60, 70, 80]:
            selected = [row for row in subset if row["gemba_min_score"] <= threshold]
            low_score_by_band.append(
                {
                    "band": band,
                    "threshold": threshold,
                    "selected_n": len(selected),
                    "selected_share": len(selected) / len(subset),
                    "major_precision": sum(row["is_major"] for row in selected) / len(selected) if selected else None,
                    "error_precision": sum(row["is_error"] for row in selected) / len(selected) if selected else None,
                    "major_recall_within_band": sum(row["is_major"] for row in selected) / band_major if band_major else None,
                }
            )

    summary = {
        "metadata": {
            "created_at": datetime.now().isoformat(),
            "records": len(rows),
            "judged": str(args.judged),
            "gemba": str(args.gemba),
        },
        "correlations": correlations,
        "auc": aucs,
        "by_novelty_band": by_band,
        "budget_comparison": budget_comparison,
        "overlap": overlap,
        "gemba_miss_profile": miss_profile,
        "low_score_by_band": low_score_by_band,
    }
    args.out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    lines = ["# GEMBA and Source Novelty Interaction", ""]
    lines.append("## Correlation")
    lines.append("")
    lines.append("| Feature | Correlation with source novelty |")
    lines.append("|---|---:|")
    for key, value in correlations.items():
        lines.append(f"| {key} | {value:.3f} |")
    lines.append("")
    lines.append("## AUC")
    lines.append("")
    lines.append("| Metric | Major vs non-major | Major vs valid | Error vs valid |")
    lines.append("|---|---:|---:|---:|")
    for metric, row in sorted(aucs.items(), key=lambda item: item[1]["major_vs_nonmajor"] or 0, reverse=True):
        lines.append(f"| {metric} | {row['major_vs_nonmajor']:.3f} | {row['major_vs_valid']:.3f} | {row['error_vs_valid']:.3f} |")
    lines.append("")
    lines.append("## GEMBA AUC Within Novelty Bands")
    lines.append("")
    lines.append("| Band | n | Major n | GEMBA mean risk AUC | GEMBA min risk AUC | Score range AUC | Source novelty AUC |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for band, row in by_band.items():
        lines.append(
            f"| {band} | {row['n']} | {row['major']} | "
            f"{row['auc']['gemba_mean_risk']:.3f} | {row['auc']['gemba_min_risk']:.3f} | "
            f"{row['auc']['gemba_score_range']:.3f} | {row['auc']['source_novelty_index']:.3f} |"
        )
    lines.append("")
    lines.append("## Overlap Between GEMBA Mean Risk and Source Novelty")
    lines.append("")
    lines.append("| Budget | GEMBA major | Novelty major | Overlap | Novelty-unique | GEMBA-unique | Union recall | Equal-combo major |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for row in overlap:
        lines.append(
            f"| {fmt_pct(row['budget'], 0)} | {row['gemba_major']} | {row['novelty_major']} | {row['overlap_major']} | "
            f"{row['novelty_unique_over_gemba']} | {row['gemba_unique_over_novelty']} | {fmt_pct(row['union_major_recall'])} | {row['combo_major']} |"
        )
    lines.append("")
    lines.append("## GEMBA Miss Profile")
    lines.append("")
    lines.append("| GEMBA budget | Missed major n | Missed novelty mean | Caught novelty mean | Missed high-novelty share | Caught high-novelty share |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for budget, row in miss_profile.items():
        lines.append(
            f"| {fmt_pct(float(budget), 0)} | {row['missed_n']} | {row['missed_mean_novelty']:.3f} | "
            f"{row['caught_mean_novelty']:.3f} | {fmt_pct(row['missed_high_novelty_share'])} | {fmt_pct(row['caught_high_novelty_share'])} |"
        )
    lines.append("")
    lines.append("## Interpretation")
    lines.append("")
    lines.append("- Source novelty correlates moderately with GEMBA risk and score wobble.")
    lines.append("- GEMBA does not appear to fail specifically on high-novelty passages; it remains strong inside each novelty band.")
    lines.append("- Adding source novelty to GEMBA worsens ranking relative to GEMBA mean risk alone.")
    lines.append("- Source novelty catches few major errors missed by GEMBA at the same nominal budget, especially once GEMBA budget reaches 10-20%.")
    lines.append("- Source novelty remains useful as a cheap upstream prior, but not as a strong correction to GEMBA once GEMBA has been computed.")
    args.out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"Records: {len(rows):,}")
    print("Correlations with novelty:")
    for key, value in correlations.items():
        print(f"  {key:18s} {value:.3f}")
    print("\nTop AUCs:")
    for metric, row in sorted(aucs.items(), key=lambda item: item[1]["major_vs_nonmajor"] or 0, reverse=True):
        print(f"  {metric:34s} major_auc={row['major_vs_nonmajor']:.3f} major_valid={row['major_vs_valid']:.3f}")
    print(f"Wrote {args.out_md}")
    print(f"Wrote {args.out_json}")


if __name__ == "__main__":
    main()

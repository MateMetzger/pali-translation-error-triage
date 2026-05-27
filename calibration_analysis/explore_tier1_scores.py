#!/usr/bin/env python3
"""Explore Tier 1 risk scores without tuning and testing on the same labels.

The calibration sample is stratified by the existing preliminary risk score.
For a candidate Tier 1 score, this script estimates corpus-level recall and
precision by weighting each sampled risk stratum back to its population size.

Two analyses are reported:

1. Apparent estimates using all 3,000 labels. These are useful for screening.
2. Five-fold stratified cross-validation for a small grid of non-negative
   novelty/peer/source-candidate weights. Each fold selects weights on the
   training labels and reports the held-out estimate.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FEATURES = PACKAGE_ROOT / "full_corpus_metrics" / "full_corpus_features.csv"
DEFAULT_JUDGED = PACKAGE_ROOT / "calibration_set" / "judge_outputs" / "calibration_sample_3000_judged.json"
DEFAULT_OUT_MD = Path(__file__).resolve().parent / "tier1_score_exploration.md"
DEFAULT_OUT_JSON = Path(__file__).resolve().parent / "tier1_score_exploration.json"

STRATA = ["very_high", "high", "upper_mid_20_40", "medium", "lower_mid_60_80", "low"]
FEATURES_TO_Z = [
    "source_novelty_index",
    "candidate_distance_to_peer_centroid",
    "source_candidate_distance",
    "normalized_peer_centroid_drift",
    "source_rarity_content_df10",
    "source_rarity_char5_df3",
    "length_abs_log_ratio_source",
]
BUDGETS = [0.01, 0.05, 0.10, 0.20]


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def fmt_pct(value: float | None, digits: int = 1) -> str:
    if value is None:
        return "n/a"
    return f"{100 * value:.{digits}f}%"


def as_bool(value: str) -> bool:
    return str(value).strip().lower() == "true"


def load_features(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            for key in [
                "source_novelty_index",
                "candidate_distance_to_peer_centroid",
                "source_candidate_distance",
                "normalized_peer_centroid_drift",
                "source_rarity_content_df10",
                "source_rarity_char5_df3",
                "length_ratio_source",
            ]:
                row[key] = float(row[key])
            row["hard_anomaly"] = as_bool(row["hard_anomaly"])
            row["length_abs_log_ratio_source"] = abs(math.log(max(row["length_ratio_source"], 1e-9)))
            rows.append(row)
    return rows


def add_zscores(rows: list[dict[str, Any]]) -> None:
    for feature in FEATURES_TO_Z:
        values = [row[feature] for row in rows]
        mean = statistics.fmean(values)
        std = statistics.stdev(values)
        for row in rows:
            row[f"z_{feature}"] = (row[feature] - mean) / std if std else 0.0


def add_original_strata(rows: list[dict[str, Any]]) -> None:
    for row in rows:
        row["score_original_equal"] = (
            row["z_source_novelty_index"]
            + row["z_candidate_distance_to_peer_centroid"]
            + row["z_source_candidate_distance"]
        )
    ranked = sorted(
        rows,
        key=lambda row: (
            row["hard_anomaly"],
            row["score_original_equal"],
            row["candidate_distance_to_peer_centroid"],
            row["source_candidate_distance"],
            row["source_novelty_index"],
            row["model"],
            row["passage_id"],
        ),
        reverse=True,
    )
    n = len(ranked)
    for index, row in enumerate(ranked, start=1):
        row["original_risk_rank"] = index
        if index <= 500:
            stratum = "very_high"
        elif index <= math.ceil(0.20 * n):
            stratum = "high"
        elif index <= math.ceil(0.40 * n):
            stratum = "upper_mid_20_40"
        elif index <= math.ceil(0.60 * n):
            stratum = "medium"
        elif index <= math.ceil(0.80 * n):
            stratum = "lower_mid_60_80"
        else:
            stratum = "low"
        row["original_risk_stratum"] = stratum


def add_candidate_scores(rows: list[dict[str, Any]]) -> dict[str, str]:
    for row in rows:
        novelty = row["z_source_novelty_index"]
        peer = row["z_candidate_distance_to_peer_centroid"]
        source = row["z_source_candidate_distance"]
        rarity = row["z_source_rarity_content_df10"]
        char_rarity = row["z_source_rarity_char5_df3"]
        length = row["z_length_abs_log_ratio_source"]
        norm_peer = row["z_normalized_peer_centroid_drift"]
        row["score_peer_only"] = peer
        row["score_source_novelty_only"] = novelty
        row["score_source_candidate_only"] = source
        row["score_normalized_peer_only"] = norm_peer
        row["score_source_rarity_only"] = rarity
        row["score_char_rarity_only"] = char_rarity
        row["score_length_only"] = length
        row["score_novelty_peer_equal"] = novelty + peer
        row["score_novelty_peer_source_equal"] = novelty + peer + source
        row["score_novelty_heavy"] = 0.50 * novelty + 0.35 * peer + 0.15 * source
        row["score_cv_novelty_peer"] = 0.70 * novelty + 0.30 * peer
        row["score_peer_heavy"] = 0.30 * novelty + 0.55 * peer + 0.15 * source
        row["score_max_novelty_peer"] = max(novelty, peer)
        row["score_max_novelty_peer_source"] = max(novelty, peer, source)
        row["score_novelty_peer_rarity"] = novelty + peer + 0.5 * rarity
        row["score_novelty_peer_char_rarity"] = novelty + peer + 0.5 * char_rarity
    return {
        "score_original_equal": "Original equal composite: novelty + peer + source-candidate",
        "score_peer_only": "Peer-centroid distance only",
        "score_source_novelty_only": "Source novelty only",
        "score_source_candidate_only": "Source-candidate embedding distance only",
        "score_normalized_peer_only": "Normalized peer drift only",
        "score_source_rarity_only": "Refined source rarity only",
        "score_char_rarity_only": "Character 5-gram rarity only",
        "score_length_only": "Source/candidate length anomaly only",
        "score_novelty_peer_equal": "Novelty + peer equal",
        "score_novelty_peer_source_equal": "Novelty + peer + source equal",
        "score_novelty_heavy": "Novelty-heavy composite",
        "score_cv_novelty_peer": "CV-selected simple composite: 0.7 novelty + 0.3 peer",
        "score_peer_heavy": "Peer-heavy composite",
        "score_max_novelty_peer": "Max(novelty, peer)",
        "score_max_novelty_peer_source": "Max(novelty, peer, source)",
        "score_novelty_peer_rarity": "Novelty + peer + 0.5 source rarity",
        "score_novelty_peer_char_rarity": "Novelty + peer + 0.5 char rarity",
    }


def make_weighted_score(rows: list[dict[str, Any]], name: str, weights: tuple[float, float, float]) -> None:
    wn, wp, ws = weights
    for row in rows:
        row[name] = (
            wn * row["z_source_novelty_index"]
            + wp * row["z_candidate_distance_to_peer_centroid"]
            + ws * row["z_source_candidate_distance"]
        )


def population_by_stratum(rows: list[dict[str, Any]]) -> dict[str, int]:
    out = {stratum: 0 for stratum in STRATA}
    for row in rows:
        out[row["original_risk_stratum"]] += 1
    return out


def load_judged(path: Path, full_by_key: dict[tuple[str, str], dict[str, Any]]) -> list[dict[str, Any]]:
    data = read_json(path)
    rows = []
    for item in data["items"]:
        panel = item["panel_adjudication"]
        full = full_by_key[(item["model"], item["passage_id"])]
        rows.append(
            {
                "calibration_id": item["calibration_id"],
                "model": item["model"],
                "passage_id": item["passage_id"],
                "sampling_stratum": item["risk_stratum"],
                "is_major": bool(panel["is_major_error"]),
                "is_minor": bool(panel["is_error"]) and panel["panel_severity"] == "MINOR",
                "is_error": bool(panel["is_error"]),
                "full": full,
            }
        )
    return rows


def assign_folds(rows: list[dict[str, Any]], k: int = 5) -> None:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[row["sampling_stratum"]].append(row)
    for stratum, subset in groups.items():
        subset.sort(key=lambda row: hashlib.sha256(row["calibration_id"].encode("utf-8")).hexdigest())
        for index, row in enumerate(subset):
            row["fold"] = index % k


def top_keys(full_rows: list[dict[str, Any]], score: str, budget: float) -> set[tuple[str, str]]:
    n = max(1, math.ceil(budget * len(full_rows)))
    ranked = sorted(full_rows, key=lambda row: row[score], reverse=True)
    return {(row["model"], row["passage_id"]) for row in ranked[:n]}


def estimate_for_score(
    sample_rows: list[dict[str, Any]],
    full_rows: list[dict[str, Any]],
    score: str,
    budget: float,
) -> dict[str, Any]:
    selected = top_keys(full_rows, score, budget)
    populations = population_by_stratum(full_rows)
    selected_pop = {stratum: 0 for stratum in STRATA}
    for row in full_rows:
        if (row["model"], row["passage_id"]) in selected:
            selected_pop[row["original_risk_stratum"]] += 1

    totals = {"major": 0.0, "minor": 0.0, "error": 0.0}
    caught = {"major": 0.0, "minor": 0.0, "error": 0.0}
    sparse = []

    for stratum in STRATA:
        subset = [row for row in sample_rows if row["sampling_stratum"] == stratum]
        if not subset:
            sparse.append({"stratum": stratum, "reason": "no sample rows"})
            continue
        selected_subset = [
            row
            for row in subset
            if (row["model"], row["passage_id"]) in selected
        ]
        n_pop = populations[stratum]
        n_selected_pop = selected_pop[stratum]

        for label, key in [("major", "is_major"), ("minor", "is_minor"), ("error", "is_error")]:
            rate_all = sum(bool(row[key]) for row in subset) / len(subset)
            totals[label] += n_pop * rate_all
            if n_selected_pop == 0:
                continue
            if not selected_subset:
                sparse.append({"stratum": stratum, "selected_population": n_selected_pop, "selected_sample": 0})
                continue
            rate_selected = sum(bool(row[key]) for row in selected_subset) / len(selected_subset)
            caught[label] += n_selected_pop * rate_selected

    reviewed = sum(selected_pop.values())
    return {
        "score": score,
        "budget": budget,
        "reviewed": reviewed,
        "reviewed_share": reviewed / len(full_rows),
        "major_caught": caught["major"],
        "minor_caught": caught["minor"],
        "error_caught": caught["error"],
        "major_total": totals["major"],
        "minor_total": totals["minor"],
        "error_total": totals["error"],
        "major_recall": caught["major"] / totals["major"] if totals["major"] else None,
        "minor_recall": caught["minor"] / totals["minor"] if totals["minor"] else None,
        "error_recall": caught["error"] / totals["error"] if totals["error"] else None,
        "major_precision": caught["major"] / reviewed if reviewed else None,
        "error_precision": caught["error"] / reviewed if reviewed else None,
        "valid_false_positive_rate": 1 - (caught["error"] / reviewed) if reviewed else None,
        "sparse_cells": sparse,
    }


def grid_weights(step: float = 0.1) -> list[tuple[float, float, float]]:
    ticks = [round(i * step, 10) for i in range(int(1 / step) + 1)]
    out = []
    for novelty in ticks:
        for peer in ticks:
            source = round(1.0 - novelty - peer, 10)
            if source < -1e-9:
                continue
            if source < 0:
                source = 0.0
            out.append((novelty, peer, source))
    return out


def cross_validated_weight_search(
    sample_rows: list[dict[str, Any]],
    full_rows: list[dict[str, Any]],
    budget: float,
    target: str = "major_recall",
) -> dict[str, Any]:
    weights = grid_weights(0.1)
    fold_results = []
    for fold in range(5):
        train = [row for row in sample_rows if row["fold"] != fold]
        test = [row for row in sample_rows if row["fold"] == fold]
        best = None
        best_weight = None
        for weight in weights:
            name = f"score_grid_{weight[0]:.1f}_{weight[1]:.1f}_{weight[2]:.1f}"
            make_weighted_score(full_rows, name, weight)
            train_result = estimate_for_score(train, full_rows, name, budget)
            value = train_result[target]
            if value is not None and (best is None or value > best[target]):
                best = train_result
                best_weight = weight
        assert best_weight is not None
        selected_name = f"score_grid_{best_weight[0]:.1f}_{best_weight[1]:.1f}_{best_weight[2]:.1f}"
        test_result = estimate_for_score(test, full_rows, selected_name, budget)
        fold_results.append(
            {
                "fold": fold,
                "selected_weight": {
                    "source_novelty": best_weight[0],
                    "peer_centroid": best_weight[1],
                    "source_candidate": best_weight[2],
                },
                "train": best,
                "test": test_result,
            }
        )
    return {
        "budget": budget,
        "target": target,
        "fold_results": fold_results,
        "mean_test_major_recall": statistics.fmean(row["test"]["major_recall"] for row in fold_results),
        "mean_test_error_recall": statistics.fmean(row["test"]["error_recall"] for row in fold_results),
        "mean_test_major_precision": statistics.fmean(row["test"]["major_precision"] for row in fold_results),
        "selected_weights": [row["selected_weight"] for row in fold_results],
    }


def write_markdown(path: Path, results: dict[str, Any]) -> None:
    lines = ["# Tier 1 Score Exploration"]
    lines.append("")
    lines.append("This is exploratory. Apparent estimates use all labels; cross-validation is used only for the small weight search.")
    lines.append("")
    lines.append("## Apparent Full-Corpus Estimates At 20% Review Budget")
    lines.append("")
    lines.append("| Score | Major recall | Minor recall | Any-error recall | Major precision | Any-error precision | False-positive rate |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    rows = [
        row
        for row in results["apparent_estimates"]
        if abs(row["budget"] - 0.20) < 1e-9
    ]
    rows.sort(key=lambda row: row["major_recall"] or 0, reverse=True)
    for row in rows:
        label = results["score_labels"].get(row["score"], row["score"])
        lines.append(
            f"| {label} | {fmt_pct(row['major_recall'])} | {fmt_pct(row['minor_recall'])} | "
            f"{fmt_pct(row['error_recall'])} | {fmt_pct(row['major_precision'])} | "
            f"{fmt_pct(row['error_precision'])} | {fmt_pct(row['valid_false_positive_rate'])} |"
        )
    lines.append("")
    lines.append("## Fixed-Score Budget Curves For Leading Scores")
    lines.append("")
    leading = [
        "score_source_novelty_only",
        "score_peer_only",
        "score_original_equal",
        "score_novelty_peer_equal",
        "score_novelty_heavy",
        "score_cv_novelty_peer",
        "score_max_novelty_peer",
    ]
    lines.append("| Score | Budget | Major recall | Minor recall | Any-error recall | Major precision |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for row in results["apparent_estimates"]:
        if row["score"] not in leading:
            continue
        label = results["score_labels"].get(row["score"], row["score"])
        lines.append(
            f"| {label} | {fmt_pct(row['budget'], 0)} | {fmt_pct(row['major_recall'])} | "
            f"{fmt_pct(row['minor_recall'])} | {fmt_pct(row['error_recall'])} | {fmt_pct(row['major_precision'])} |"
        )
    lines.append("")
    lines.append("## Cross-Validated Weight Search")
    lines.append("")
    cv = results["cv_weight_search_20pct_major_recall"]
    lines.append(
        f"At a 20% review budget, fold-wise weight selection optimized major-error recall on training folds. "
        f"Mean held-out major recall was {fmt_pct(cv['mean_test_major_recall'])}; "
        f"mean held-out any-error recall was {fmt_pct(cv['mean_test_error_recall'])}; "
        f"mean held-out major precision was {fmt_pct(cv['mean_test_major_precision'])}."
    )
    lines.append("")
    lines.append("| Fold | Selected novelty | Selected peer | Selected source-candidate | Held-out major recall | Held-out major precision |")
    lines.append("|---:|---:|---:|---:|---:|---:|")
    for row in cv["fold_results"]:
        w = row["selected_weight"]
        test = row["test"]
        lines.append(
            f"| {row['fold']} | {w['source_novelty']:.1f} | {w['peer_centroid']:.1f} | "
            f"{w['source_candidate']:.1f} | {fmt_pct(test['major_recall'])} | {fmt_pct(test['major_precision'])} |"
        )
    lines.append("")
    lines.append("## Interpretation")
    lines.append("")
    lines.append("- Source novelty alone remains a surprisingly strong Tier 1 recall signal for major errors.")
    lines.append("- Peer-centroid distance is the strongest translation-specific cheap signal.")
    lines.append("- The current equal composite is competitive, but probably underweights source novelty for a recall-first Tier 1 router.")
    lines.append("- Because source novelty is source-side only, it should not be used as a final error detector; it is best interpreted as a difficulty prior for routing to deeper checks.")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Explore Tier 1 scoring variants.")
    parser.add_argument("--features", type=Path, default=DEFAULT_FEATURES)
    parser.add_argument("--judged", type=Path, default=DEFAULT_JUDGED)
    parser.add_argument("--out-md", type=Path, default=DEFAULT_OUT_MD)
    parser.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    args = parser.parse_args()

    full_rows = load_features(args.features)
    add_zscores(full_rows)
    add_original_strata(full_rows)
    score_labels = add_candidate_scores(full_rows)
    full_by_key = {(row["model"], row["passage_id"]): row for row in full_rows}
    sample_rows = load_judged(args.judged, full_by_key)
    assign_folds(sample_rows)

    apparent = []
    for score in score_labels:
        for budget in BUDGETS:
            apparent.append(estimate_for_score(sample_rows, full_rows, score, budget))

    cv = cross_validated_weight_search(sample_rows, full_rows, budget=0.20, target="major_recall")

    results = {
        "metadata": {
            "feature_table": str(args.features),
            "judged_file": str(args.judged),
            "n_full_rows": len(full_rows),
            "n_sample_rows": len(sample_rows),
            "budgets": BUDGETS,
        },
        "score_labels": score_labels,
        "apparent_estimates": apparent,
        "cv_weight_search_20pct_major_recall": cv,
    }
    args.out_json.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_markdown(args.out_md, results)

    print(f"Full rows: {len(full_rows):,}")
    print(f"Sample rows: {len(sample_rows):,}")
    print("Top apparent 20% scores by major recall:")
    top20 = [row for row in apparent if abs(row["budget"] - 0.20) < 1e-9]
    top20.sort(key=lambda row: row["major_recall"] or 0, reverse=True)
    for row in top20[:8]:
        print(
            f"  {score_labels[row['score']]:45s} major={fmt_pct(row['major_recall'])} "
            f"minor={fmt_pct(row['minor_recall'])} error={fmt_pct(row['error_recall'])} "
            f"major_precision={fmt_pct(row['major_precision'])}"
        )
    print(
        "CV selected-weight mean held-out major recall:",
        fmt_pct(cv["mean_test_major_recall"]),
        "major precision:",
        fmt_pct(cv["mean_test_major_precision"]),
    )
    print(f"Wrote {args.out_md}")
    print(f"Wrote {args.out_json}")


if __name__ == "__main__":
    main()

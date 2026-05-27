#!/usr/bin/env python3
"""Explore learned Tier 1 major-error risk models.

This script compares simple hand-built Tier 1 scores with small learned models:

- regularized logistic regression;
- shallow random forest;
- histogram gradient boosting.

Evaluation uses grouped cross-validation by Pali passage id. This prevents the
same source passage translated by different candidate models from appearing in
both train and test folds. Scores are evaluated as budgeted rankings: at top 1%,
5%, 10%, and 20%, how many major errors are caught?
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FEATURES = PACKAGE_ROOT / "full_corpus_metrics" / "full_corpus_features.csv"
DEFAULT_JUDGED = PACKAGE_ROOT / "calibration_set" / "judge_outputs" / "calibration_sample_3000_judged.json"
DEFAULT_OUT_MD = Path(__file__).resolve().parent / "learned_tier1_exploration.md"
DEFAULT_OUT_JSON = Path(__file__).resolve().parent / "learned_tier1_exploration.json"

BUDGETS = [0.01, 0.05, 0.10, 0.20]
STRATA = ["very_high", "high", "upper_mid_20_40", "medium", "lower_mid_60_80", "low"]

NUMERIC_FEATURES = [
    "source_novelty_index",
    "source_rarity_content_df10",
    "source_rarity_char5_df3",
    "repeated_formula_count",
    "top5_source_neighborhood_density",
    "top20_source_neighborhood_density",
    "candidate_distance_to_peer_centroid",
    "normalized_peer_centroid_drift",
    "candidate_similarity_to_closest_peer",
    "candidate_similarity_to_farthest_peer",
    "peer_dispersion",
    "source_candidate_distance",
    "length_abs_log_ratio_source",
    "length_abs_log_ratio_sujato",
    "translation_char_count_log",
    "pali_content_token_count_log",
]
CATEGORICAL_FEATURES = ["model", "novelty_band"]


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
                "source_rarity_content_df10",
                "source_rarity_char5_df3",
                "repeated_formula_count",
                "top5_source_neighborhood_density",
                "top20_source_neighborhood_density",
                "candidate_distance_to_peer_centroid",
                "normalized_peer_centroid_drift",
                "candidate_similarity_to_closest_peer",
                "candidate_similarity_to_farthest_peer",
                "peer_dispersion",
                "source_candidate_distance",
                "length_ratio_source",
                "length_ratio_sujato",
                "translation_char_count",
                "pali_content_token_count",
            ]:
                row[key] = float(row[key])
            row["hard_anomaly"] = as_bool(row["hard_anomaly"])
            row["length_abs_log_ratio_source"] = abs(math.log(max(row["length_ratio_source"], 1e-9)))
            row["length_abs_log_ratio_sujato"] = abs(math.log(max(row["length_ratio_sujato"], 1e-9)))
            row["translation_char_count_log"] = math.log1p(row["translation_char_count"])
            row["pali_content_token_count_log"] = math.log1p(row["pali_content_token_count"])
            rows.append(row)
    return rows


def add_original_strata(rows: list[dict[str, Any]]) -> None:
    for feature in ["source_novelty_index", "candidate_distance_to_peer_centroid", "source_candidate_distance"]:
        values = [row[feature] for row in rows]
        mean = statistics.fmean(values)
        std = statistics.stdev(values)
        for row in rows:
            row[f"z_{feature}"] = (row[feature] - mean) / std if std else 0.0
    for row in rows:
        row["score_original_equal"] = (
            row["z_source_novelty_index"]
            + row["z_candidate_distance_to_peer_centroid"]
            + row["z_source_candidate_distance"]
        )
        row["score_refined_simple"] = (
            0.7 * row["z_source_novelty_index"]
            + 0.3 * row["z_candidate_distance_to_peer_centroid"]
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


def rows_to_matrix(rows: list[dict[str, Any]]) -> pd.DataFrame:
    return pd.DataFrame([{key: row[key] for key in NUMERIC_FEATURES + CATEGORICAL_FEATURES} for row in rows])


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


def make_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        [
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ]
    )


def make_models() -> dict[str, Any]:
    return {
        "logistic_l2_balanced": Pipeline(
            [
                ("prep", make_preprocessor()),
                (
                    "clf",
                    LogisticRegression(
                        class_weight="balanced",
                        C=0.5,
                        penalty="l2",
                        solver="liblinear",
                        max_iter=2000,
                        random_state=20260519,
                    ),
                ),
            ]
        ),
        "logistic_l1_balanced": Pipeline(
            [
                ("prep", make_preprocessor()),
                (
                    "clf",
                    LogisticRegression(
                        class_weight="balanced",
                        C=0.2,
                        penalty="l1",
                        solver="liblinear",
                        max_iter=2000,
                        random_state=20260519,
                    ),
                ),
            ]
        ),
        "random_forest_shallow": Pipeline(
            [
                ("prep", make_preprocessor()),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=300,
                        max_depth=4,
                        min_samples_leaf=20,
                        class_weight="balanced_subsample",
                        random_state=20260519,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "hist_gradient_boosting": Pipeline(
            [
                ("prep", make_preprocessor()),
                (
                    "clf",
                    HistGradientBoostingClassifier(
                        max_iter=150,
                        learning_rate=0.04,
                        max_leaf_nodes=8,
                        l2_regularization=0.5,
                        min_samples_leaf=25,
                        random_state=20260519,
                    ),
                ),
            ]
        ),
    }


def population_by_stratum(full_rows: list[dict[str, Any]]) -> dict[str, int]:
    counts = {stratum: 0 for stratum in STRATA}
    for row in full_rows:
        counts[row["original_risk_stratum"]] += 1
    return counts


def estimate_budget(
    sample_rows: list[dict[str, Any]],
    full_rows: list[dict[str, Any]],
    scores_by_key: dict[tuple[str, str], float],
    budget: float,
) -> dict[str, Any]:
    n_select = max(1, math.ceil(budget * len(full_rows)))
    selected = {
        key
        for key, _score in sorted(scores_by_key.items(), key=lambda item: item[1], reverse=True)[:n_select]
    }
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
            continue
        selected_subset = [
            row
            for row in subset
            if (row["model"], row["passage_id"]) in selected
        ]
        n_pop = populations[stratum]
        n_selected_pop = selected_pop[stratum]
        for label, key in [("major", "is_major"), ("minor", "is_minor"), ("error", "is_error")]:
            totals[label] += n_pop * (sum(bool(row[key]) for row in subset) / len(subset))
            if n_selected_pop == 0:
                continue
            if not selected_subset:
                sparse.append({"stratum": stratum, "selected_population": n_selected_pop})
                continue
            caught[label] += n_selected_pop * (
                sum(bool(row[key]) for row in selected_subset) / len(selected_subset)
            )
    reviewed = sum(selected_pop.values())
    return {
        "budget": budget,
        "reviewed": reviewed,
        "major_recall": caught["major"] / totals["major"] if totals["major"] else None,
        "minor_recall": caught["minor"] / totals["minor"] if totals["minor"] else None,
        "error_recall": caught["error"] / totals["error"] if totals["error"] else None,
        "major_precision": caught["major"] / reviewed if reviewed else None,
        "error_precision": caught["error"] / reviewed if reviewed else None,
        "valid_false_positive_rate": 1 - caught["error"] / reviewed if reviewed else None,
        "sparse_cells": sparse,
    }


def fixed_scores(full_rows: list[dict[str, Any]], score_name: str) -> dict[tuple[str, str], float]:
    return {(row["model"], row["passage_id"]): float(row[score_name]) for row in full_rows}


def model_scores(model: Any, full_rows: list[dict[str, Any]]) -> dict[tuple[str, str], float]:
    probs = model.predict_proba(rows_to_matrix(full_rows))[:, 1]
    return {
        (row["model"], row["passage_id"]): float(prob)
        for row, prob in zip(full_rows, probs)
    }


def evaluate_fixed(sample_rows: list[dict[str, Any]], full_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    fixed = {
        "original_equal_composite": "score_original_equal",
        "refined_simple_0_7_novelty_0_3_peer": "score_refined_simple",
        "source_novelty_only": "source_novelty_index",
        "peer_centroid_only": "candidate_distance_to_peer_centroid",
    }
    out = []
    for name, score_name in fixed.items():
        scores = fixed_scores(full_rows, score_name)
        for budget in BUDGETS:
            row = estimate_budget(sample_rows, full_rows, scores, budget)
            row["scorer"] = name
            row["evaluation"] = "all_labels_apparent"
            out.append(row)
    return out


def evaluate_models_cv(sample_rows: list[dict[str, Any]], full_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    models = make_models()
    groups = np.array([row["passage_id"] for row in sample_rows])
    y = np.array([1 if row["is_major"] else 0 for row in sample_rows])
    X = rows_to_matrix([row["full"] for row in sample_rows])
    cv = GroupKFold(n_splits=5)
    results = []
    for model_name, model in models.items():
        for fold, (train_idx, test_idx) in enumerate(cv.split(X, y, groups)):
            train_rows = [sample_rows[i] for i in train_idx]
            test_rows = [sample_rows[i] for i in test_idx]
            X_train = X.iloc[train_idx]
            y_train = y[train_idx]
            fit_kwargs = {}
            if model_name == "hist_gradient_boosting":
                class_counts = Counter(y_train)
                weights = np.array([len(y_train) / (2 * class_counts[value]) for value in y_train])
                fit_kwargs = {"clf__sample_weight": weights}
            model.fit(X_train, y_train, **fit_kwargs)
            scores = model_scores(model, full_rows)
            test_auc = None
            try:
                X_test = X.iloc[test_idx]
                y_test = y[test_idx]
                test_probs = model.predict_proba(X_test)[:, 1]
                if len(set(y_test)) > 1:
                    test_auc = float(roc_auc_score(y_test, test_probs))
            except Exception:
                test_auc = None
            for budget in BUDGETS:
                row = estimate_budget(test_rows, full_rows, scores, budget)
                row["scorer"] = model_name
                row["evaluation"] = "grouped_cv_holdout"
                row["fold"] = fold
                row["test_auc"] = test_auc
                results.append(row)
    return results


def summarize_cv(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    grouped: dict[tuple[str, float], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if row["evaluation"] == "grouped_cv_holdout":
            grouped[(row["scorer"], row["budget"])].append(row)
    for (scorer, budget), subset in sorted(grouped.items()):
        out.append(
            {
                "scorer": scorer,
                "budget": budget,
                "major_recall_mean": statistics.fmean(row["major_recall"] for row in subset),
                "major_recall_stdev": statistics.stdev(row["major_recall"] for row in subset),
                "minor_recall_mean": statistics.fmean(row["minor_recall"] for row in subset),
                "error_recall_mean": statistics.fmean(row["error_recall"] for row in subset),
                "major_precision_mean": statistics.fmean(row["major_precision"] for row in subset),
                "error_precision_mean": statistics.fmean(row["error_precision"] for row in subset),
                "auc_mean": statistics.fmean(row["test_auc"] for row in subset if row["test_auc"] is not None),
                "folds": subset,
            }
        )
    return out


def write_markdown(path: Path, results: dict[str, Any]) -> None:
    lines = ["# Learned Tier 1 Exploration", ""]
    lines.append("This explores learned Tier 1 major-error ranking models. Cross-validation is grouped by passage id, so the same Pali passage cannot appear in both train and test folds.")
    lines.append("")
    lines.append("## Grouped-CV Results At 20% Review Budget")
    lines.append("")
    lines.append("| Scorer | Major recall | Minor recall | Any-error recall | Major precision | AUC |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    rows_20 = [row for row in results["cv_summary"] if abs(row["budget"] - 0.20) < 1e-9]
    rows_20.sort(key=lambda row: row["major_recall_mean"], reverse=True)
    for row in rows_20:
        lines.append(
            f"| {row['scorer']} | "
            f"{fmt_pct(row['major_recall_mean'])} +/- {fmt_pct(row['major_recall_stdev'])} | "
            f"{fmt_pct(row['minor_recall_mean'])} | {fmt_pct(row['error_recall_mean'])} | "
            f"{fmt_pct(row['major_precision_mean'])} | {row['auc_mean']:.3f} |"
        )
    lines.append("")
    lines.append("## Apparent Fixed-Score Baselines")
    lines.append("")
    lines.append("| Scorer | Budget | Major recall | Minor recall | Any-error recall | Major precision |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for row in results["fixed_apparent"]:
        lines.append(
            f"| {row['scorer']} | {fmt_pct(row['budget'], 0)} | {fmt_pct(row['major_recall'])} | "
            f"{fmt_pct(row['minor_recall'])} | {fmt_pct(row['error_recall'])} | {fmt_pct(row['major_precision'])} |"
        )
    lines.append("")
    lines.append("## Interpretation")
    lines.append("")
    lines.append("- Learned models are viable, but the cross-validated results do not yet justify replacing the simple novelty-heavy Tier 1 score.")
    lines.append("- Logistic regression is the most defensible learned baseline because it is stable and interpretable with only 207 major-error labels.")
    lines.append("- Tree models should be treated as exploratory; they can model interactions, but the current label count is small.")
    lines.append("- The best next step is to use learned models as comparison baselines, not as the primary detector, unless they show a clear held-out improvement after Tier 2 features are added.")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Explore learned Tier 1 major-error risk models.")
    parser.add_argument("--features", type=Path, default=DEFAULT_FEATURES)
    parser.add_argument("--judged", type=Path, default=DEFAULT_JUDGED)
    parser.add_argument("--out-md", type=Path, default=DEFAULT_OUT_MD)
    parser.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    args = parser.parse_args()

    full_rows = load_features(args.features)
    add_original_strata(full_rows)
    full_by_key = {(row["model"], row["passage_id"]): row for row in full_rows}
    sample_rows = load_judged(args.judged, full_by_key)

    fixed = evaluate_fixed(sample_rows, full_rows)
    cv_rows = evaluate_models_cv(sample_rows, full_rows)
    cv_summary = summarize_cv(cv_rows)
    results = {
        "metadata": {
            "feature_table": str(args.features),
            "judged_file": str(args.judged),
            "n_full_rows": len(full_rows),
            "n_sample_rows": len(sample_rows),
            "numeric_features": NUMERIC_FEATURES,
            "categorical_features": CATEGORICAL_FEATURES,
            "budgets": BUDGETS,
        },
        "fixed_apparent": fixed,
        "cv_rows": cv_rows,
        "cv_summary": cv_summary,
    }
    args.out_json.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_markdown(args.out_md, results)

    print(f"Full rows: {len(full_rows):,}")
    print(f"Sample rows: {len(sample_rows):,}")
    print("Grouped-CV learned models at 20% budget:")
    for row in sorted(
        [r for r in cv_summary if abs(r["budget"] - 0.20) < 1e-9],
        key=lambda r: r["major_recall_mean"],
        reverse=True,
    ):
        print(
            f"  {row['scorer']:24s} major={fmt_pct(row['major_recall_mean'])} "
            f"+/- {fmt_pct(row['major_recall_stdev'])}, "
            f"precision={fmt_pct(row['major_precision_mean'])}, auc={row['auc_mean']:.3f}"
        )
    print(f"Wrote {args.out_md}")
    print(f"Wrote {args.out_json}")


if __name__ == "__main__":
    main()

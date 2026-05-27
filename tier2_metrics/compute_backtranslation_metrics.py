#!/usr/bin/env python3
"""Compute lexical metrics for English->Pali backtranslations.

The script uses the completed 3,000-item calibration backtranslation file and
the panel labels from the judged calibration file. It reports standalone metric
performance, combinations with the refined Tier 1 score, and overlap of caught
major errors.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import statistics
import unicodedata
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CORPUS = PACKAGE_ROOT / "corpus_sampling" / "final_sujato_test_corpus.json"
DEFAULT_FEATURES = PACKAGE_ROOT / "full_corpus_metrics" / "full_corpus_features.csv"
DEFAULT_JUDGED = PACKAGE_ROOT / "calibration_set" / "judge_outputs" / "calibration_sample_3000_judged.json"
DEFAULT_BACKTRANSLATIONS = (
    Path(__file__).resolve().parent
    / "backtranslations"
    / "openai-gpt-5.5_calibration_3000_backtranslations.json"
)
DEFAULT_OUT_JSON = Path(__file__).resolve().parent / "backtranslation_metrics_3000.json"
DEFAULT_OUT_CSV = Path(__file__).resolve().parent / "backtranslation_metrics_3000.csv"
DEFAULT_OUT_MD = Path(__file__).resolve().parent / "backtranslation_metrics_3000.md"

BUDGETS = [0.01, 0.05, 0.10, 0.20]
STRATA = ["very_high", "high", "upper_mid_20_40", "medium", "lower_mid_60_80", "low"]
WORD_RE = re.compile(r"[\wāīūṅñṭḍṇḷṃṁĀĪŪṄÑṬḌṆḶṂ]+", flags=re.UNICODE)
PALI_STOPWORDS = {
    "atha",
    "ca",
    "ce",
    "eva",
    "evaṃ",
    "ha",
    "hi",
    "iti",
    "kho",
    "me",
    "na",
    "no",
    "nu",
    "pana",
    "pi",
    "taṃ",
    "te",
    "ti",
    "vā",
    "ve",
}


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def fmt_pct(value: float | None, digits: int = 1) -> str:
    if value is None:
        return "n/a"
    return f"{100 * value:.{digits}f}%"


def as_bool(value: str) -> bool:
    return str(value).strip().lower() == "true"


def normalize_pali(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    return text.replace("ṁ", "ṃ").replace("Ṃ", "ṃ").lower()


def word_tokens(text: str) -> list[str]:
    return WORD_RE.findall(normalize_pali(text))


def content_tokens(text: str) -> list[str]:
    return [token for token in word_tokens(text) if len(token) >= 4 and token not in PALI_STOPWORDS]


def char_ngrams(text: str, n: int = 5) -> list[str]:
    text = normalize_pali(text)
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"[^\wāīūṅñṭḍṇḷṃ ]+", "", text, flags=re.UNICODE).strip()
    if len(text) < n:
        return [text] if text else []
    return [text[i : i + n] for i in range(len(text) - n + 1)]


def idf(df: Counter[str], n_docs: int, token: str) -> float:
    return math.log((n_docs + 1) / (df.get(token, 0) + 1)) + 1


def weighted_recall(source_tokens: list[str], target_tokens: list[str], df: Counter[str], n_docs: int, max_df: int) -> float:
    source_filtered = [token for token in source_tokens if df[token] <= max_df]
    if not source_filtered:
        return 0.0
    target_set = set(target_tokens)
    denominator = sum(idf(df, n_docs, token) for token in source_filtered)
    numerator = sum(idf(df, n_docs, token) for token in source_filtered if token in target_set)
    return numerator / denominator if denominator else 0.0


def weighted_jaccard(a_tokens: list[str], b_tokens: list[str], df: Counter[str], n_docs: int) -> float:
    a = Counter(a_tokens)
    b = Counter(b_tokens)
    vocab = set(a) | set(b)
    if not vocab:
        return 0.0
    numerator = 0.0
    denominator = 0.0
    for token in vocab:
        weight = idf(df, n_docs, token)
        numerator += min(a[token], b[token]) * weight
        denominator += max(a[token], b[token]) * weight
    return numerator / denominator if denominator else 0.0


def chrf(source: str, target: str, max_n: int = 6, beta: float = 2.0) -> float:
    source = normalize_pali(source)
    target = normalize_pali(target)
    scores = []
    for n in range(1, max_n + 1):
        src = Counter(char_ngrams(source, n))
        tgt = Counter(char_ngrams(target, n))
        overlap = sum(min(src[token], tgt[token]) for token in set(src) | set(tgt))
        precision = overlap / sum(tgt.values()) if tgt else 0.0
        recall = overlap / sum(src.values()) if src else 0.0
        if precision == 0.0 and recall == 0.0:
            scores.append(0.0)
        else:
            beta2 = beta * beta
            scores.append((1 + beta2) * precision * recall / (beta2 * precision + recall))
    return float(np.mean(scores)) if scores else 0.0


def build_df(corpus: list[dict[str, Any]], tokenizer) -> tuple[Counter[str], int]:
    df: Counter[str] = Counter()
    for item in corpus:
        df.update(set(tokenizer(item["pali"])))
    return df, len(corpus)


def load_corpus(path: Path) -> list[dict[str, Any]]:
    return read_json(path)["passages"]


def load_features(path: Path) -> dict[tuple[str, str], dict[str, Any]]:
    rows = []
    values = defaultdict(list)
    with path.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            for key in [
                "source_novelty_index",
                "candidate_distance_to_peer_centroid",
                "source_candidate_distance",
            ]:
                row[key] = float(row[key])
                values[key].append(row[key])
            row["hard_anomaly"] = as_bool(row["hard_anomaly"])
            rows.append(row)
    stats = {key: (statistics.fmean(vals), statistics.stdev(vals)) for key, vals in values.items()}
    for row in rows:
        row["refined_tier1_score"] = (
            0.7 * ((row["source_novelty_index"] - stats["source_novelty_index"][0]) / stats["source_novelty_index"][1])
            + 0.3
            * (
                (row["candidate_distance_to_peer_centroid"] - stats["candidate_distance_to_peer_centroid"][0])
                / stats["candidate_distance_to_peer_centroid"][1]
            )
        )
        row["original_equal_score"] = sum((row[key] - stats[key][0]) / stats[key][1] for key in stats)
    ranked = sorted(
        rows,
        key=lambda row: (
            row["hard_anomaly"],
            row["original_equal_score"],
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
    return {(row["model"], row["passage_id"]): row for row in rows}


def zscore_values(records: list[dict[str, Any]], source_key: str, target_key: str) -> None:
    values = [float(record[source_key]) for record in records]
    mean = statistics.fmean(values)
    std = statistics.stdev(values)
    for record in records:
        record[target_key] = (record[source_key] - mean) / std if std else 0.0


def add_composite_scores(records: list[dict[str, Any]]) -> None:
    for key in [
        "bt_char5_weighted_jaccard_risk",
        "bt_chrf_risk",
        "bt_content_weighted_jaccard_risk",
        "bt_char5_recall_df10_risk",
        "refined_tier1_score",
    ]:
        zscore_values(records, key, f"z_{key}")
    for record in records:
        record["bt_char5_plus_tier1"] = record["z_bt_char5_weighted_jaccard_risk"] + record["z_refined_tier1_score"]
        record["bt_chrf_plus_tier1"] = record["z_bt_chrf_risk"] + record["z_refined_tier1_score"]
        record["bt_content_jaccard_plus_tier1"] = record["z_bt_content_weighted_jaccard_risk"] + record["z_refined_tier1_score"]


def population_by_stratum(feature_by_key: dict[tuple[str, str], dict[str, Any]]) -> dict[str, int]:
    counts = {stratum: 0 for stratum in STRATA}
    for row in feature_by_key.values():
        counts[row["original_risk_stratum"]] += 1
    return counts


def top_selected_keys(records: list[dict[str, Any]], metric: str, budget: float) -> set[str]:
    n = max(1, math.ceil(budget * len(records)))
    return {record["calibration_id"] for record in sorted(records, key=lambda row: row[metric], reverse=True)[:n]}


def auc_pairwise(records: list[dict[str, Any]], metric: str, positive_key: str, negative_filter) -> float | None:
    positives = [record[metric] for record in records if record[positive_key]]
    negatives = [record[metric] for record in records if negative_filter(record)]
    if not positives or not negatives:
        return None
    wins = 0.0
    for p in positives:
        for n in negatives:
            if p > n:
                wins += 1
            elif p == n:
                wins += 0.5
    return wins / (len(positives) * len(negatives))


def estimate_budget(records: list[dict[str, Any]], metric: str, budget: float) -> dict[str, Any]:
    selected = top_selected_keys(records, metric, budget)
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
        "valid_false_positive_rate_labeled": 1 - caught_error / reviewed if reviewed else None,
        "selected_ids": sorted(selected),
    }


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


def overlap_analysis(records: list[dict[str, Any]], metric_a: str, metric_b: str, budget: float) -> dict[str, Any]:
    a = top_selected_keys(records, metric_a, budget)
    b = top_selected_keys(records, metric_b, budget)
    major_ids = {record["calibration_id"] for record in records if record["is_major"]}
    a_major = a & major_ids
    b_major = b & major_ids
    union = a_major | b_major
    intersection = a_major & b_major
    return {
        "metric_a": metric_a,
        "metric_b": metric_b,
        "budget": budget,
        "a_major_caught": len(a_major),
        "b_major_caught": len(b_major),
        "overlap_major": len(intersection),
        "a_unique_major": len(a_major - b_major),
        "b_unique_major": len(b_major - a_major),
        "union_major": len(union),
        "total_major_labeled": len(major_ids),
        "union_major_recall_labeled": len(union) / len(major_ids) if major_ids else None,
    }


def load_records(args: argparse.Namespace) -> tuple[list[dict[str, Any]], dict[tuple[str, str], dict[str, Any]]]:
    corpus = load_corpus(args.corpus)
    content_df, n_docs = build_df(corpus, content_tokens)
    char5_df, _ = build_df(corpus, lambda text: char_ngrams(text, 5))
    judged = read_json(args.judged)
    judged_by_id = {item["calibration_id"]: item for item in judged["items"]}
    bt = read_json(args.backtranslations)
    feature_by_key = load_features(args.features)

    records = []
    for item in bt["items"]:
        judged_item = judged_by_id[item["calibration_id"]]
        panel = judged_item["panel_adjudication"]
        source_pali = judged_item["pali"]
        backtranslated = item["pali_backtranslation"]
        source_content = content_tokens(source_pali)
        bt_content = content_tokens(backtranslated)
        source_char5 = char_ngrams(source_pali, 5)
        bt_char5 = char_ngrams(backtranslated, 5)
        feature = feature_by_key[(item["candidate_model"], item["passage_id"])]
        record = {
            "calibration_id": item["calibration_id"],
            "passage_id": item["passage_id"],
            "candidate_model": item["candidate_model"],
            "risk_stratum": item["risk_stratum"],
            "novelty_band": item["novelty_band"],
            "is_major": bool(panel["is_major_error"]),
            "is_minor": bool(panel["is_error"]) and panel["panel_severity"] == "MINOR",
            "is_error": bool(panel["is_error"]),
            "refined_tier1_score": feature["refined_tier1_score"],
            "bt_content_recall_df3_risk": 1.0 - weighted_recall(source_content, bt_content, content_df, n_docs, 3),
            "bt_content_recall_df10_risk": 1.0 - weighted_recall(source_content, bt_content, content_df, n_docs, 10),
            "bt_char5_recall_df3_risk": 1.0 - weighted_recall(source_char5, bt_char5, char5_df, n_docs, 3),
            "bt_char5_recall_df10_risk": 1.0 - weighted_recall(source_char5, bt_char5, char5_df, n_docs, 10),
            "bt_content_weighted_jaccard_risk": 1.0 - weighted_jaccard(source_content, bt_content, content_df, n_docs),
            "bt_char5_weighted_jaccard_risk": 1.0 - weighted_jaccard(source_char5, bt_char5, char5_df, n_docs),
            "bt_chrf_risk": 1.0 - chrf(source_pali, backtranslated),
            "source_pali_char_count": len(source_pali),
            "backtranslation_char_count": len(backtranslated),
            "backtranslation_length_ratio": len(backtranslated) / max(1, len(source_pali)),
        }
        records.append(record)
    add_composite_scores(records)
    return records, feature_by_key


def write_csv(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(records[0].keys())
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)


def write_markdown(path: Path, summary: dict[str, Any]) -> None:
    lines = ["# Backtranslation Metrics: 3,000 Calibration Items", ""]
    lines.append("These are local lexical metrics computed from GPT-5.5 English-to-Pali backtranslations.")
    lines.append("")
    lines.append("## AUC Summary")
    lines.append("")
    lines.append("| Metric | Major vs non-major | Error vs valid | Major vs valid | Major vs minor |")
    lines.append("|---|---:|---:|---:|---:|")
    ranked = sorted(
        summary["metric_auc"].items(),
        key=lambda item: item[1]["major_vs_nonmajor_auc"] or 0,
        reverse=True,
    )
    for metric, row in ranked:
        lines.append(
            f"| {metric} | {row['major_vs_nonmajor_auc']:.3f} | {row['error_vs_valid_auc']:.3f} | "
            f"{row['major_vs_valid_auc']:.3f} | {row['major_vs_minor_auc']:.3f} |"
        )
    lines.append("")
    lines.append("## Labeled-Sample Budget Curves")
    lines.append("")
    lines.append("| Metric | Budget | Major recall | Minor recall | Any-error recall | Major precision | Any-error precision |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for row in summary["budget_curves"]:
        if row["budget"] not in {0.05, 0.10, 0.20}:
            continue
        lines.append(
            f"| {row['metric']} | {fmt_pct(row['budget'], 0)} | {fmt_pct(row['major_recall_labeled'])} | "
            f"{fmt_pct(row['minor_recall_labeled'])} | {fmt_pct(row['error_recall_labeled'])} | "
            f"{fmt_pct(row['major_precision_labeled'])} | {fmt_pct(row['error_precision_labeled'])} |"
        )
    lines.append("")
    lines.append("## Overlap With Refined Tier 1 At 20%")
    lines.append("")
    lines.append("| Metric | Tier 1 major | Metric major | Overlap | Metric-unique | Union major recall |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for row in summary["overlap_with_tier1_20pct"]:
        lines.append(
            f"| {row['metric_b']} | {row['a_major_caught']} | {row['b_major_caught']} | "
            f"{row['overlap_major']} | {row['b_unique_major']} | {fmt_pct(row['union_major_recall_labeled'])} |"
        )
    lines.append("")
    lines.append("## Initial Interpretation")
    lines.append("")
    lines.append("- Backtranslation lexical risks should be judged both by standalone ranking and by whether they catch major errors missed by refined Tier 1.")
    lines.append("- If a backtranslation metric has moderate standalone recall but many unique caught major errors, it is valuable for a Tier 2 cascade.")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute lexical backtranslation metrics over calibration items.")
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    parser.add_argument("--features", type=Path, default=DEFAULT_FEATURES)
    parser.add_argument("--judged", type=Path, default=DEFAULT_JUDGED)
    parser.add_argument("--backtranslations", type=Path, default=DEFAULT_BACKTRANSLATIONS)
    parser.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    parser.add_argument("--out-csv", type=Path, default=DEFAULT_OUT_CSV)
    parser.add_argument("--out-md", type=Path, default=DEFAULT_OUT_MD)
    args = parser.parse_args()

    records, feature_by_key = load_records(args)
    metrics = [
        "refined_tier1_score",
        "bt_char5_weighted_jaccard_risk",
        "bt_chrf_risk",
        "bt_content_weighted_jaccard_risk",
        "bt_char5_recall_df10_risk",
        "bt_content_recall_df10_risk",
        "bt_char5_recall_df3_risk",
        "bt_content_recall_df3_risk",
        "bt_char5_plus_tier1",
        "bt_chrf_plus_tier1",
        "bt_content_jaccard_plus_tier1",
    ]
    aucs = metric_summary(records, metrics)
    budget_curves = [
        estimate_budget(records, metric, budget)
        for metric in metrics
        for budget in BUDGETS
    ]
    overlap_metrics = [
        "bt_char5_weighted_jaccard_risk",
        "bt_chrf_risk",
        "bt_content_weighted_jaccard_risk",
        "bt_char5_plus_tier1",
        "bt_chrf_plus_tier1",
        "bt_content_jaccard_plus_tier1",
    ]
    overlaps = [
        overlap_analysis(records, "refined_tier1_score", metric, 0.20)
        for metric in overlap_metrics
    ]
    summary = {
        "metadata": {
            "created_at": datetime.now().isoformat(),
            "records": len(records),
            "corpus": str(args.corpus),
            "features": str(args.features),
            "judged": str(args.judged),
            "backtranslations": str(args.backtranslations),
            "note": "Budget curves are labeled-sample curves because backtranslation metrics exist only for calibration items, not all 46,479 full-corpus instances.",
        },
        "metric_auc": aucs,
        "budget_curves": [{k: v for k, v in row.items() if k != "selected_ids"} for row in budget_curves],
        "overlap_with_tier1_20pct": overlaps,
    }
    args.out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_csv(args.out_csv, records)
    write_markdown(args.out_md, summary)

    print(f"Records: {len(records):,}")
    print("Top metrics by major-vs-nonmajor AUC:")
    for metric, row in sorted(aucs.items(), key=lambda item: item[1]["major_vs_nonmajor_auc"] or 0, reverse=True)[:8]:
        print(
            f"  {metric:36s} major_auc={row['major_vs_nonmajor_auc']:.3f} "
            f"major_vs_valid={row['major_vs_valid_auc']:.3f}"
        )
    print("\n20% labeled-sample budget:")
    for row in sorted(
        [r for r in budget_curves if abs(r["budget"] - 0.20) < 1e-9],
        key=lambda r: r["major_recall_labeled"] or 0,
        reverse=True,
    )[:8]:
        print(
            f"  {row['metric']:36s} major_recall={fmt_pct(row['major_recall_labeled'])} "
            f"major_precision={fmt_pct(row['major_precision_labeled'])} "
            f"error_recall={fmt_pct(row['error_recall_labeled'])}"
        )
    print(f"Wrote {args.out_md}")
    print(f"Wrote {args.out_json}")
    print(f"Wrote {args.out_csv}")


if __name__ == "__main__":
    main()

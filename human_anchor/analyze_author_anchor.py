#!/usr/bin/env python3
"""Analyze the completed human/author anchor set."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ANCHOR = Path(__file__).resolve().parent / "final_anchor.json"
DEFAULT_MANIFEST = Path(__file__).resolve().parent / "author_anchor_500_manifest.csv"
DEFAULT_JUDGED = PACKAGE_ROOT / "calibration_set" / "judge_outputs" / "calibration_sample_3000_judged.json"
DEFAULT_STRONG_GEMBA = PACKAGE_ROOT / "tier2_metrics" / "gemba_metrics_3000.csv"
DEFAULT_PEER_GEMBA = PACKAGE_ROOT / "tier2_metrics" / "peer_gemba_metrics_3000.csv"
DEFAULT_OUT_JSON = Path(__file__).resolve().parent / "author_anchor_analysis.json"
DEFAULT_OUT_MD = Path(__file__).resolve().parent / "author_anchor_analysis.md"

LABELS = ["VALID", "MINOR", "MAJOR"]
JUDGE_MODELS = [
    "openai/gpt-5.5",
    "google/gemini-3.1-pro-preview",
    "anthropic/claude-sonnet-4.6",
]
BUDGETS = [0.05, 0.10, 0.20]
THRESHOLDS = [50, 60, 70, 80]


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def fmt_pct(value: float | None, digits: int = 1) -> str:
    if value is None:
        return "n/a"
    return f"{100 * value:.{digits}f}%"


def simple_label(primary_label: str, severity: str) -> str:
    if primary_label == "VALID_VARIATION" or severity == "NONE":
        return "VALID"
    if severity not in {"MINOR", "MAJOR"}:
        raise ValueError(f"Invalid severity for non-valid label: {severity}")
    return severity


def binary_metrics(gold: list[bool], pred: list[bool]) -> dict[str, Any]:
    tp = sum(g and p for g, p in zip(gold, pred))
    fp = sum((not g) and p for g, p in zip(gold, pred))
    fn = sum(g and (not p) for g, p in zip(gold, pred))
    tn = sum((not g) and (not p) for g, p in zip(gold, pred))
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if tp + fn else None,
        "specificity": tn / (tn + fp) if tn + fp else None,
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
        "npv": tn / (tn + fn) if tn + fn else None,
    }


def cohen_kappa(gold: list[str], pred: list[str]) -> float:
    n = len(gold)
    observed = sum(g == p for g, p in zip(gold, pred)) / n
    gold_counts = Counter(gold)
    pred_counts = Counter(pred)
    expected = sum(gold_counts[label] * pred_counts[label] for label in LABELS) / (n * n)
    return (observed - expected) / (1 - expected) if expected != 1 else 0.0


def agreement_metrics(gold: list[str], pred: list[str]) -> dict[str, Any]:
    confusion = {gold_label: {pred_label: 0 for pred_label in LABELS} for gold_label in LABELS}
    for g, p in zip(gold, pred):
        confusion[g][p] += 1
    exact = sum(g == p for g, p in zip(gold, pred)) / len(gold)
    return {
        "label_counts": dict(Counter(pred)),
        "exact_accuracy": exact,
        "cohen_kappa_3class": cohen_kappa(gold, pred),
        "confusion_gold_rows_pred_columns": confusion,
        "binary_error": binary_metrics([g != "VALID" for g in gold], [p != "VALID" for p in pred]),
        "major_error": binary_metrics([g == "MAJOR" for g in gold], [p == "MAJOR" for p in pred]),
    }


def auc(values: list[float], positives: list[bool]) -> float | None:
    pos = [v for v, p in zip(values, positives) if p]
    neg = [v for v, p in zip(values, positives) if not p]
    if not pos or not neg:
        return None
    wins = 0.0
    for p in pos:
        for n in neg:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return wins / (len(pos) * len(neg))


def load_csv_by_id(path: Path) -> dict[str, dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as f:
        return {row["calibration_id"]: row for row in csv.DictReader(f)}


def budget_curve(records: list[dict[str, Any]], metric: str, budget: float) -> dict[str, Any]:
    n = max(1, math.ceil(budget * len(records)))
    selected = sorted(records, key=lambda row: row[metric], reverse=True)[:n]
    selected_ids = {row["anchor_id"] for row in selected}
    gold_major = [row["author_label"] == "MAJOR" for row in records]
    gold_error = [row["author_label"] != "VALID" for row in records]
    pred = [row["anchor_id"] in selected_ids for row in records]
    major = binary_metrics(gold_major, pred)
    error = binary_metrics(gold_error, pred)
    return {
        "metric": metric,
        "budget": budget,
        "selected_n": n,
        "major_recall": major["recall"],
        "major_precision": major["precision"],
        "error_recall": error["recall"],
        "error_precision": error["precision"],
    }


def threshold_curve(records: list[dict[str, Any]], prefix: str, threshold: int) -> dict[str, Any]:
    key = f"{prefix}_gemba_low_count_le_{threshold}"
    selected_ids = {row["anchor_id"] for row in records if row[key] >= 1}
    pred = [row["anchor_id"] in selected_ids for row in records]
    major = binary_metrics([row["author_label"] == "MAJOR" for row in records], pred)
    error = binary_metrics([row["author_label"] != "VALID" for row in records], pred)
    return {
        "panel": prefix,
        "threshold": threshold,
        "selected_n": len(selected_ids),
        "selected_share": len(selected_ids) / len(records),
        "major_recall": major["recall"],
        "major_precision": major["precision"],
        "error_recall": error["recall"],
        "error_precision": error["precision"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze completed author anchor labels.")
    parser.add_argument("--anchor", type=Path, default=DEFAULT_ANCHOR)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--judged", type=Path, default=DEFAULT_JUDGED)
    parser.add_argument("--strong-gemba", type=Path, default=DEFAULT_STRONG_GEMBA)
    parser.add_argument("--peer-gemba", type=Path, default=DEFAULT_PEER_GEMBA)
    parser.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    parser.add_argument("--out-md", type=Path, default=DEFAULT_OUT_MD)
    args = parser.parse_args()

    anchor = read_json(args.anchor)["items"]
    manifest = load_csv_by_id(args.manifest)
    judged = {item["calibration_id"]: item for item in read_json(args.judged)["items"]}
    strong_gemba = load_csv_by_id(args.strong_gemba)
    peer_gemba = load_csv_by_id(args.peer_gemba)

    records: list[dict[str, Any]] = []
    for item in anchor:
        calibration_id = item["calibration_id"]
        author = item["author_adjudication"]
        author_label = simple_label(author["primary_label"], author["severity"])
        panel_manifest = manifest[calibration_id]
        panel_label = "VALID" if panel_manifest["panel_is_error"] == "False" else panel_manifest["panel_severity"]
        record = {
            "anchor_id": item["anchor_id"],
            "calibration_id": calibration_id,
            "passage_id": item["passage_id"],
            "author_label": author_label,
            "panel_label": panel_label,
            "model": panel_manifest["model"],
            "sampling_group": panel_manifest["human_anchor_sampling_group"],
            "risk_stratum": panel_manifest["risk_stratum"],
            "novelty_band": panel_manifest["novelty_band"],
        }
        for prefix, row in [("strong", strong_gemba[calibration_id]), ("peer", peer_gemba[calibration_id])]:
            for key in ["gemba_mean_risk", "gemba_min_score_risk", "gemba_score_range"]:
                record[f"{prefix}_{key}"] = float(row[key])
            for threshold in THRESHOLDS:
                record[f"{prefix}_gemba_low_count_le_{threshold}"] = float(row[f"gemba_low_count_le_{threshold}"])
        records.append(record)

    gold = [row["author_label"] for row in records]
    panel_pred = [row["panel_label"] for row in records]
    individual = {}
    for model in JUDGE_MODELS:
        pred = []
        for row in records:
            judgment = judged[row["calibration_id"]]["llm_judge_adjudications"][model]
            pred.append(simple_label(judgment["primary_label"], judgment["severity"]))
        individual[model] = agreement_metrics(gold, pred)

    gemba_auc = {}
    for prefix in ["strong", "peer"]:
        for metric in ["gemba_mean_risk", "gemba_min_score_risk", "gemba_score_range"]:
            key = f"{prefix}_{metric}"
            values = [row[key] for row in records]
            non_minor_records = [row for row in records if row["author_label"] != "MINOR"]
            gemba_auc[key] = {
                "major_vs_nonmajor_auc": auc(values, [row["author_label"] == "MAJOR" for row in records]),
                "error_vs_valid_auc": auc(values, [row["author_label"] != "VALID" for row in records]),
                "major_vs_valid_auc": auc(
                    [row[key] for row in non_minor_records],
                    [row["author_label"] == "MAJOR" for row in non_minor_records],
                ),
            }

    budget_curves = [
        budget_curve(records, metric, budget)
        for metric in ["strong_gemba_mean_risk", "peer_gemba_mean_risk"]
        for budget in BUDGETS
    ]
    threshold_curves = [
        threshold_curve(records, prefix, threshold)
        for prefix in ["strong", "peer"]
        for threshold in THRESHOLDS
    ]

    panel_agreement = agreement_metrics(gold, panel_pred)
    summary = {
        "metadata": {
            "anchor": str(args.anchor),
            "items": len(records),
            "note": "The 500-item author anchor is diagnostically enriched around GEMBA behavior and is not a prevalence-estimating random sample.",
        },
        "author_label_counts": dict(Counter(gold)),
        "llm_panel_vs_author": panel_agreement,
        "individual_judges_vs_author": individual,
        "gemba_vs_author_auc": gemba_auc,
        "gemba_budget_curves": budget_curves,
        "gemba_threshold_curves": threshold_curves,
        "sampling_group_counts": dict(Counter(row["sampling_group"] for row in records)),
        "model_counts": dict(Counter(row["model"] for row in records)),
    }
    args.out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    lines = ["# Author Anchor Analysis", ""]
    lines.append("The 500-item author anchor is diagnostically enriched around GEMBA behavior; percentages should not be read as corpus prevalence.")
    lines.append("")
    lines.append("## Author Labels")
    lines.append("")
    lines.append("| Label | Count |")
    lines.append("|---|---:|")
    for label in LABELS:
        lines.append(f"| {label} | {summary['author_label_counts'].get(label, 0)} |")
    lines.append("")
    lines.append("## LLM Panel vs Author")
    lines.append("")
    lines.append(f"- Three-class exact agreement: {fmt_pct(panel_agreement['exact_accuracy'])}")
    lines.append(f"- Three-class Cohen's kappa: {panel_agreement['cohen_kappa_3class']:.3f}")
    be = panel_agreement["binary_error"]
    bm = panel_agreement["major_error"]
    lines.append(f"- Binary ERROR recall/precision: {fmt_pct(be['recall'])} / {fmt_pct(be['precision'])}")
    lines.append(f"- MAJOR recall/precision: {fmt_pct(bm['recall'])} / {fmt_pct(bm['precision'])}")
    lines.append("")
    lines.append("| Author \\ Panel | VALID | MINOR | MAJOR |")
    lines.append("|---|---:|---:|---:|")
    conf = panel_agreement["confusion_gold_rows_pred_columns"]
    for label in LABELS:
        lines.append(f"| {label} | {conf[label]['VALID']} | {conf[label]['MINOR']} | {conf[label]['MAJOR']} |")
    lines.append("")
    lines.append("## Individual Judges vs Author")
    lines.append("")
    lines.append("| Judge | Exact | Kappa | ERROR recall | ERROR precision | MAJOR recall | MAJOR precision |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for model, row in individual.items():
        lines.append(
            f"| {model} | {fmt_pct(row['exact_accuracy'])} | {row['cohen_kappa_3class']:.3f} | "
            f"{fmt_pct(row['binary_error']['recall'])} | {fmt_pct(row['binary_error']['precision'])} | "
            f"{fmt_pct(row['major_error']['recall'])} | {fmt_pct(row['major_error']['precision'])} |"
        )
    lines.append("")
    lines.append("## GEMBA vs Author AUC")
    lines.append("")
    lines.append("| Metric | Major vs non-major | Major vs valid | Error vs valid |")
    lines.append("|---|---:|---:|---:|")
    for metric, row in gemba_auc.items():
        lines.append(
            f"| {metric} | {row['major_vs_nonmajor_auc']:.3f} | "
            f"{row['major_vs_valid_auc']:.3f} | {row['error_vs_valid_auc']:.3f} |"
        )
    lines.append("")
    lines.append("## GEMBA Mean-Risk Budget Curves")
    lines.append("")
    lines.append("| Metric | Budget | Major recall | Major precision | Error recall | Error precision |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for row in budget_curves:
        lines.append(
            f"| {row['metric']} | {fmt_pct(row['budget'], 0)} | {fmt_pct(row['major_recall'])} | "
            f"{fmt_pct(row['major_precision'])} | {fmt_pct(row['error_recall'])} | {fmt_pct(row['error_precision'])} |"
        )
    lines.append("")
    lines.append("## Single-Low-Score Thresholds")
    lines.append("")
    lines.append("| Panel | Rule | Selected | Major recall | Major precision | Error recall | Error precision |")
    lines.append("|---|---|---:|---:|---:|---:|---:|")
    for row in threshold_curves:
        lines.append(
            f"| {row['panel']} | any score <= {row['threshold']} | {row['selected_n']} ({fmt_pct(row['selected_share'])}) | "
            f"{fmt_pct(row['major_recall'])} | {fmt_pct(row['major_precision'])} | "
            f"{fmt_pct(row['error_recall'])} | {fmt_pct(row['error_precision'])} |"
        )
    lines.append("")
    lines.append("## Interpretation")
    lines.append("")
    lines.append("- The LLM panel is strongly anchored for high-sensitivity triage: it misses very few author-labeled errors or major errors.")
    lines.append("- The panel is conservative and overcalls errors, especially minor errors: many panel-minor items are author-valid.")
    lines.append("- Panel-major is much more reliable than panel-minor: most panel-major items are at least author-confirmed errors.")
    lines.append("- Strong GEMBA remains highly predictive against author labels, although weaker than against LLM-panel labels.")
    lines.append("- Peer GEMBA remains useful but is much weaker against author labels, supporting the judge-dependence conclusion.")
    args.out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"Items: {len(records)}")
    print("Author labels:", dict(Counter(gold)))
    print(f"Panel exact={panel_agreement['exact_accuracy']:.3f} kappa={panel_agreement['cohen_kappa_3class']:.3f}")
    print(
        f"Panel ERROR recall/precision={be['recall']:.3f}/{be['precision']:.3f}; "
        f"MAJOR recall/precision={bm['recall']:.3f}/{bm['precision']:.3f}"
    )
    print(f"Wrote {args.out_md}")
    print(f"Wrote {args.out_json}")


if __name__ == "__main__":
    main()

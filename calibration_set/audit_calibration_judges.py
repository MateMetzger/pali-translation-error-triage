#!/usr/bin/env python3
"""Summarize completed LLM judge outputs for the calibration sample."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any


CALIBRATION_DIR = Path(__file__).resolve().parent
DEFAULT_INPUT = CALIBRATION_DIR / "judge_outputs" / "calibration_sample_3000_judged.json"
DEFAULT_OUTPUT = CALIBRATION_DIR / "judge_outputs" / "calibration_judge_audit_summary.json"
VALID_PRIMARY = {"ERROR", "VALID_VARIATION"}
VALID_SEVERITY = {"NONE", "MINOR", "MAJOR"}


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def summarize(path: Path) -> dict[str, Any]:
    data = read_json(path)
    metadata = data.get("metadata", {})
    items = data.get("items", [])
    judge_models = metadata.get("judge_models_requested") or metadata.get("default_judge_models") or []

    by_model: dict[str, dict[str, Any]] = {}
    completed_calls = 0
    schema_issues = 0

    for model in judge_models:
        labels: Counter[str] = Counter()
        severities: Counter[str] = Counter()
        categories: Counter[str] = Counter()
        empty_rationales = 0
        completed = 0

        for item in items:
            adjudications = item.get("llm_judge_adjudications") or {}
            adjudication = adjudications.get(model)
            if not adjudication:
                continue
            completed += 1
            completed_calls += 1

            primary = adjudication.get("primary_label")
            severity = adjudication.get("severity")
            labels[primary] += 1
            severities[severity] += 1
            if primary not in VALID_PRIMARY or severity not in VALID_SEVERITY:
                schema_issues += 1
            if primary == "VALID_VARIATION" and severity != "NONE":
                schema_issues += 1
            if primary == "ERROR" and severity == "NONE":
                schema_issues += 1

            for category in adjudication.get("error_categories") or []:
                categories[category] += 1
            if not str(adjudication.get("rationale") or "").strip():
                empty_rationales += 1

        by_model[model] = {
            "completed_calls": completed,
            "labels": dict(labels),
            "severities": dict(severities),
            "top_error_categories": categories.most_common(),
            "empty_rationales": empty_rationales,
        }

    completed_full_items = 0
    partial_items = 0
    for item in items:
        adjudications = item.get("llm_judge_adjudications") or {}
        n_done = sum(1 for model in judge_models if model in adjudications)
        if n_done == len(judge_models):
            completed_full_items += 1
        elif n_done:
            partial_items += 1

    panel_labels: Counter[str] = Counter()
    panel_severities: Counter[str] = Counter()
    unanimous_primary = 0
    unanimous_severity = 0
    severity_disagreement = 0
    category_votes: Counter[str] = Counter()

    for item in items:
        panel = item.get("panel_adjudication") or {}
        if not panel:
            continue
        panel_labels[panel.get("panel_primary_label")] += 1
        panel_severities[panel.get("panel_severity")] += 1
        unanimous_primary += int(bool(panel.get("unanimous_primary_label")))
        unanimous_severity += int(bool(panel.get("unanimous_severity")))
        severity_disagreement += int(bool(panel.get("severity_disagreement")))
        category_votes.update(panel.get("error_category_vote_counts") or {})

    return {
        "created_at": datetime.now().isoformat(),
        "source_file": path.relative_to(CALIBRATION_DIR.parent).as_posix(),
        "items": len(items),
        "judge_models": judge_models,
        "completed_calls": completed_calls,
        "expected_calls": len(items) * len(judge_models),
        "completed_full_items": completed_full_items,
        "partial_items": partial_items,
        "schema_issues": schema_issues,
        "by_model": by_model,
        "panel": {
            "labels": dict(panel_labels),
            "severities": dict(panel_severities),
            "agreement": {
                "unanimous_primary": unanimous_primary,
                "unanimous_severity": unanimous_severity,
                "split_primary": len(items) - unanimous_primary,
                "split_severity": len(items) - unanimous_severity,
                "severity_disagreement": severity_disagreement,
            },
            "top_error_categories": category_votes.most_common(),
        },
        "usage_by_model": data.get("usage_by_model", {}),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit completed calibration judge outputs.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    summary = summarize(args.input)
    write_json(args.output, summary)
    print(f"Items: {summary['items']:,}")
    print(f"Completed calls: {summary['completed_calls']:,}/{summary['expected_calls']:,}")
    print(f"Schema issues: {summary['schema_issues']}")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()

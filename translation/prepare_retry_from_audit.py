#!/usr/bin/env python3
"""Prepare anomalous translation instances for retry.

This script does not call any API. It reads the refined audit report, backs up a
model output file, and removes the retry-recommended passage IDs from
translations and translation_failures so translate_final_corpus.py will resume
only those passages.
"""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
TRANSLATION_DIR = Path(__file__).resolve().parent
DEFAULT_REPORT = TRANSLATION_DIR / "deep_translation_audit_report_refined.json"
OUTPUT_DIR = TRANSLATION_DIR / "outputs"

MODEL_FILES = {
    "deepseek": "deepseek-deepseek-v4-pro_reasoning-none.json",
    "qwen": "qwen-qwen3.6-plus_reasoning-none.json",
    "grok": "x-ai-grok-4.3_reasoning-none.json",
}


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json_atomic(path: Path, data: Any) -> None:
    tmp = path.with_name(f"{path.name}.tmp")
    with tmp.open("w", encoding="utf-8") as f:
        f.write(json.dumps(data, ensure_ascii=False, indent=2))
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def backup_output(path: Path) -> Path:
    data = read_json(path)
    backup_dir = path.parent / "backups"
    backup_dir.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    backup = backup_dir / f"{path.stem}.before-anomaly-retry.{stamp}.json"
    write_json_atomic(backup, data)
    return backup


def main() -> None:
    parser = argparse.ArgumentParser(description="Remove audit-flagged translations/failures so they can be retried.")
    parser.add_argument("--model", choices=sorted(MODEL_FILES), required=True)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--apply", action="store_true", help="Actually edit the output file. Default is dry-run.")
    args = parser.parse_args()

    report_path = args.report if args.report.is_absolute() else PACKAGE_ROOT / args.report
    report = read_json(report_path)
    model_info = report["models"][args.model]
    retry_ids = set(model_info.get("retry_recommended_passage_ids", []))

    output_path = OUTPUT_DIR / MODEL_FILES[args.model]
    data = read_json(output_path)
    translations = data.get("translations", {})
    failures = data.get("translation_failures", [])
    if not isinstance(translations, dict):
        raise RuntimeError("Invalid translations field")
    if not isinstance(failures, list):
        raise RuntimeError("Invalid translation_failures field")

    translation_hits = sorted(retry_ids & set(translations))
    failure_hits = [
        f for f in failures if isinstance(f, dict) and f.get("passage_id") in retry_ids
    ]
    failure_hit_ids = sorted({f.get("passage_id") for f in failure_hits})

    print(f"Model: {args.model}")
    print(f"Output: {output_path}")
    print(f"Retry IDs in report: {len(retry_ids)}")
    print(f"Will remove translations: {len(translation_hits)}")
    print(f"Will remove recorded failures: {len(failure_hits)}")
    if translation_hits:
        print("Translation IDs:", ", ".join(translation_hits))
    if failure_hit_ids:
        print("Failure IDs:", ", ".join(failure_hit_ids))

    if not args.apply:
        print("Dry run only. Re-run with --apply to modify the output file.")
        return

    backup = backup_output(output_path)
    removed_log = data.setdefault("audit_cleared_anomalies_for_retry", [])

    for pid in translation_hits:
        removed = translations.pop(pid)
        removed_log.append(
            {
                "passage_id": pid,
                "cleared_at": datetime.now().isoformat(),
                "reason": "refined_audit_retry_recommended_translation_removed",
                "removed_translation_excerpt": removed[:500],
            }
        )

    kept_failures = []
    for failure in failures:
        if isinstance(failure, dict) and failure.get("passage_id") in retry_ids:
            removed_log.append(
                {
                    "passage_id": failure.get("passage_id"),
                    "cleared_at": datetime.now().isoformat(),
                    "reason": "refined_audit_retry_recommended_failure_removed",
                    "removed_failure": failure,
                }
            )
        else:
            kept_failures.append(failure)
    data["translation_failures"] = kept_failures
    data.setdefault("metadata", {})["last_audit_retry_clear"] = datetime.now().isoformat()
    data["metadata"]["completed_passages"] = len(translations)
    data["metadata"]["failed_passages"] = len(kept_failures)

    write_json_atomic(output_path, data)
    print(f"Backup written: {backup}")
    print("Output file updated. Re-run translate_final_corpus.py for this model to fill the cleared IDs.")


if __name__ == "__main__":
    main()

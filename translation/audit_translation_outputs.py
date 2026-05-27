#!/usr/bin/env python3
"""Audit translation output files against the final test corpus.

Default mode is read-only. With --repair-source-copy, already-saved
source-copy-like translations are removed from the normal translations map so
the translation runner can retry them. Only use repair mode when that model's
translation process is stopped.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import statistics
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

from translate_final_corpus import source_copy_diagnostics


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CORPUS = PACKAGE_ROOT / "corpus_sampling" / "final_sujato_test_corpus.json"
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json_atomic(path: Path, data: Any) -> None:
    tmp_path = path.with_name(f"{path.name}.tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        f.write(json.dumps(data, ensure_ascii=False, indent=2))
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, path)


def audit_file(
    path: Path,
    passages: dict[str, dict[str, Any]],
    repair_source_copy: bool,
    clear_source_copy_failures: bool,
) -> dict[str, Any]:
    before_mtime = path.stat().st_mtime_ns
    before_size = path.stat().st_size
    data = read_json(path)
    if not isinstance(data, dict):
        raise RuntimeError(f"{path} is not a JSON object")

    translations = data.get("translations", {})
    failures = data.get("translation_failures", [])
    if not isinstance(translations, dict):
        raise RuntimeError(f"{path} has invalid translations field")
    if not isinstance(failures, list):
        raise RuntimeError(f"{path} has invalid translation_failures field")

    expected = set(passages)
    failure_ids = [f.get("passage_id") for f in failures if isinstance(f, dict)]
    completed = set(translations) | {pid for pid in failure_ids if pid}
    missing = expected - completed

    source_copy_hits: list[dict[str, Any]] = []
    short = []
    prompt_contam = []
    extreme_len = []
    ratios = []
    identical = Counter()

    for pid, text in translations.items():
        if not isinstance(text, str):
            short.append({"passage_id": pid, "reason": "non_string"})
            continue
        source = passages.get(pid, {}).get("pali", "")
        diagnostics = source_copy_diagnostics(source, text) if source else None
        if diagnostics is not None:
            source_copy_hits.append(
                {
                    "passage_id": pid,
                    "diagnostics": diagnostics,
                    "translation_excerpt": text[:220],
                }
            )
        if len(text.strip()) < 20:
            short.append({"passage_id": pid, "length": len(text.strip()), "translation_excerpt": text[:120]})
        low = text.lower()
        if any(marker in low for marker in ["translate the following", "output only", "json object", "```json", "```"]):
            prompt_contam.append({"passage_id": pid, "translation_excerpt": text[:180]})
        if source:
            ratio = len(text) / max(1, len(source))
            ratios.append(ratio)
            if ratio < 0.15 or ratio > 4.0:
                extreme_len.append(
                    {
                        "passage_id": pid,
                        "length_ratio": round(ratio, 3),
                        "source_chars": len(source),
                        "translation_chars": len(text),
                        "translation_excerpt": text[:180],
                    }
                )
        identical[re.sub(r"\s+", " ", text.strip().lower())] += 1

    repair_count = 0
    cleared_failure_count = 0
    if repair_source_copy and source_copy_hits:
        after_mtime = path.stat().st_mtime_ns
        after_size = path.stat().st_size
        if after_mtime != before_mtime or after_size != before_size:
            raise RuntimeError(f"{path} changed during audit; stop the running process before repair")

        removed_log = data.setdefault("audit_removed_source_copy_translations", [])
        for hit in source_copy_hits:
            pid = hit["passage_id"]
            removed = translations.pop(pid, None)
            if removed is None:
                continue
            repair_count += 1
            removed_log.append(
                {
                    "passage_id": pid,
                    "removed_at": datetime.now().isoformat(),
                    "reason": "source_copy_translation_removed_for_retry",
                    "diagnostics": hit["diagnostics"],
                    "removed_translation_excerpt": removed[:500],
                }
            )
        data.setdefault("metadata", {})["last_audit_repair"] = datetime.now().isoformat()
        data["metadata"]["completed_passages"] = len(data.get("translations", {}))
        write_json_atomic(path, data)

    if clear_source_copy_failures:
        after_mtime = path.stat().st_mtime_ns
        after_size = path.stat().st_size
        if after_mtime != before_mtime and not repair_source_copy:
            raise RuntimeError(f"{path} changed during audit; stop the running process before repair")
        if after_size != before_size and not repair_source_copy:
            raise RuntimeError(f"{path} changed during audit; stop the running process before repair")

        kept_failures = []
        cleared_log = data.setdefault("audit_cleared_source_copy_failures", [])
        for failure in failures:
            if isinstance(failure, dict) and failure.get("failure_type") == "source_copy_failure":
                cleared_failure_count += 1
                cleared_log.append(
                    {
                        "passage_id": failure.get("passage_id"),
                        "cleared_at": datetime.now().isoformat(),
                        "reason": "source_copy_failure_cleared_for_retry",
                        "previous_failure": failure,
                    }
                )
            else:
                kept_failures.append(failure)
        if cleared_failure_count:
            data["translation_failures"] = kept_failures
            data.setdefault("metadata", {})["last_audit_repair"] = datetime.now().isoformat()
            data["metadata"]["failed_passages"] = len(kept_failures)
            write_json_atomic(path, data)

    repeated = [
        {"count": count, "translation_excerpt": text[:180]}
        for text, count in identical.most_common(10)
        if count >= 5
    ]
    current_failures = data.get("translation_failures", failures)
    failure_types = Counter(f.get("failure_type", "<missing>") for f in current_failures if isinstance(f, dict))

    return {
        "file": path.name,
        "json_valid": True,
        "size_bytes": path.stat().st_size,
        "translations": len(translations),
        "failures": len(current_failures),
        "failure_types": dict(failure_types),
        "completed": len(completed) - repair_count - cleared_failure_count,
        "expected": len(expected),
        "missing": len(missing) + repair_count + cleared_failure_count,
        "unknown_translation_ids": len(set(translations) - expected),
        "unknown_failure_ids": len({pid for pid in failure_ids if pid} - expected),
        "short_under_20": len(short),
        "source_copy_hits": len(source_copy_hits),
        "prompt_contamination_hits": len(prompt_contam),
        "extreme_length_ratio_hits": len(extreme_len),
        "length_ratio_median": round(statistics.median(ratios), 3) if ratios else None,
        "length_ratio_mean": round(statistics.mean(ratios), 3) if ratios else None,
        "repeated_identical_translations_ge_5": repeated[:5],
        "source_copy_examples": source_copy_hits[:5],
        "extreme_length_examples": extreme_len[:5],
        "repair_removed_for_retry": repair_count,
        "cleared_source_copy_failures_for_retry": cleared_failure_count,
        "last_updated": data.get("metadata", {}).get("last_updated"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit translation output JSON files.")
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--file", type=Path, default=None, help="Audit one output JSON file")
    parser.add_argument("--repair-source-copy", action="store_true")
    parser.add_argument(
        "--clear-source-copy-failures",
        action="store_true",
        help="Remove recorded source_copy_failure entries so the translator retries them.",
    )
    args = parser.parse_args()

    corpus_path = args.corpus if args.corpus.is_absolute() else PACKAGE_ROOT / args.corpus
    corpus = read_json(corpus_path)
    passages = {p["passage_id"]: p for p in corpus["passages"]}

    if args.file:
        files = [args.file if args.file.is_absolute() else Path.cwd() / args.file]
    else:
        output_dir = args.output_dir if args.output_dir.is_absolute() else PACKAGE_ROOT / args.output_dir
        files = sorted(output_dir.glob("*.json"))

    reports = []
    for path in files:
        try:
            reports.append(audit_file(path, passages, args.repair_source_copy, args.clear_source_copy_failures))
        except Exception as exc:
            reports.append({"file": path.name, "json_valid": False, "error": f"{type(exc).__name__}: {exc}"})

    print(json.dumps({"corpus_passages": len(passages), "reports": reports}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

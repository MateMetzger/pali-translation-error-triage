#!/usr/bin/env python3
"""Create a blinded 500-item author adjudication set."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Callable


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_JUDGED = PACKAGE_ROOT / "calibration_set" / "judge_outputs" / "calibration_sample_3000_judged.json"
DEFAULT_STRONG_GEMBA = PACKAGE_ROOT / "tier2_metrics" / "gemba_metrics_3000.csv"
DEFAULT_PEER_GEMBA = PACKAGE_ROOT / "tier2_metrics" / "peer_gemba_metrics_3000.csv"
DEFAULT_OUT_JSON = Path(__file__).resolve().parent / "author_anchor_500.json"
DEFAULT_MANIFEST = Path(__file__).resolve().parent / "author_anchor_500_manifest.csv"
DEFAULT_SUMMARY = Path(__file__).resolve().parent / "author_anchor_500_summary.json"

SEED = 20260523
STRONG_TOP_SHARE = 0.20
LOW_RISK_AFTER_SHARE = 0.50

GROUP_TARGETS = [
    (
        "strong_gemba_high_panel_major",
        80,
        "Strong-GEMBA high risk, LLM panel major error",
    ),
    (
        "strong_gemba_high_panel_valid_or_minor",
        70,
        "Strong-GEMBA high risk, LLM panel valid or minor",
    ),
    (
        "outside_strong_gemba_top20_panel_error",
        100,
        "Outside strong-GEMBA top 20%, LLM panel error",
    ),
    (
        "strong_gemba_low_panel_valid",
        70,
        "Strong-GEMBA low risk, LLM panel valid",
    ),
    (
        "strong_peer_gemba_disagreement",
        80,
        "Strong-GEMBA / peer-GEMBA disagreement",
    ),
    (
        "high_novelty_low_strong_gemba",
        50,
        "High source novelty but low strong-GEMBA risk",
    ),
    (
        "random_stratified_controls",
        50,
        "Random stratified controls across model/risk strata",
    ),
]

ERROR_CATEGORIES = [
    "OMISSION_OR_TRUNCATION",
    "ADDITION_OR_HALLUCINATION",
    "NEGATION_OR_POLARITY_ERROR",
    "AGENT_OR_ROLE_ERROR",
    "DOCTRINAL_TERM_ERROR",
    "LIST_OR_NUMBER_ERROR",
    "UNRESOLVED_SOURCE_ELLIPSIS",
    "WRONG_RELATION_OR_LOGIC",
    "OVERLY_FREE_PARAPHRASE",
    "GRAMMAR_OR_FLUENCY_PROBLEM",
    "SOURCE_COPY_OR_UNTRANSLATED_PALI",
    "OTHER",
]

AUTHOR_INSTRUCTIONS = {
    "role": "You are adjudicating Pali-to-English translation quality.",
    "visible_data": [
        "passage_id",
        "pali_source",
        "sujato_reference_translation",
        "candidate_translation",
    ],
    "blinding": (
        "The author-facing items omit candidate model identity, risk stratum, "
        "GEMBA scores, LLM judge labels, and sampling group. Those are kept only "
        "in the separate manifest for later analysis."
    ),
    "task": "Decide whether the candidate is a valid translation variation or contains a translation error.",
    "important_principles": [
        "Do not assume that the candidate is wrong because it was selected for adjudication.",
        "Sujato's translation is a reference aid, not a single gold-standard wording.",
        "A candidate may differ from Sujato in register, compression, terminology, syntax, or interpretive style and still be valid if the Pali supports it.",
        "Use the Pali source as primary evidence whenever possible.",
        "Do not penalize a candidate merely for being more literal, freer, longer, or shorter than Sujato if the meaning remains defensible.",
        "If the candidate leaves substantial Pali untranslated or copies the Pali source instead of translating it, label it as ERROR with MAJOR severity.",
    ],
    "primary_labels": {
        "VALID_VARIATION": "The candidate is defensible as a translation of the Pali. Differences from Sujato are mainly valid variation.",
        "ERROR": "The candidate contains a real translation problem.",
    },
    "severity": {
        "NONE": "Use only when primary_label is VALID_VARIATION.",
        "MINOR": "A localized mistranslation, omission, awkward rendering, or terminology issue that does not substantially mislead the reader about the passage's main meaning, doctrinal point, agents, polarity, or argumentative structure.",
        "MAJOR": "An error that materially misleads the reader about the passage's meaning, such as reversing polarity, changing the agent or role, omitting an essential clause, hallucinating unsupported content, badly mishandling a doctrinal term, leaving the source untranslated, or otherwise corrupting the main claim or instruction.",
    },
    "tie_breaking": [
        "When in doubt between MINOR and MAJOR, prefer MINOR unless the expected misunderstanding is material.",
        "When in doubt between VALID_VARIATION and ERROR, choose ERROR only if there is a correction-worthy problem grounded in the Pali or reference aid.",
    ],
    "fields_to_fill": {
        "primary_label": "VALID_VARIATION or ERROR",
        "severity": "NONE, MINOR, or MAJOR",
        "error_categories": "Empty array for VALID_VARIATION; one or more allowed categories for ERROR.",
    },
    "validation_rules": [
        "If primary_label is VALID_VARIATION, severity must be NONE and error_categories must be [].",
        "If primary_label is ERROR, severity must be MINOR or MAJOR and error_categories must contain at least one category.",
        "No rationale field is included; textual explanation is intentionally not required for this 500-item set.",
    ],
    "allowed_error_categories": ERROR_CATEGORIES,
}


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def as_bool(value: str) -> bool:
    return str(value).strip().lower() == "true"


def load_gemba_csv(path: Path, prefix: str) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    with path.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            out[row["calibration_id"]] = {
                f"{prefix}_gemba_mean_score": float(row["gemba_mean_score"]),
                f"{prefix}_gemba_mean_risk": float(row["gemba_mean_risk"]),
                f"{prefix}_gemba_min_score": float(row["gemba_min_score"]),
                f"{prefix}_gemba_score_range": float(row["gemba_score_range"]),
            }
    return out


def panel_label(item: dict[str, Any]) -> str:
    panel = item["panel_adjudication"]
    if panel["is_major_error"]:
        return "MAJOR"
    if panel["is_error"]:
        return "MINOR"
    return "VALID"


def stable_digest(*parts: str) -> str:
    return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()


def add_ranks(rows: list[dict[str, Any]], key: str, out_key: str) -> None:
    ranked = sorted(rows, key=lambda row: (row[key], row["calibration_id"]), reverse=True)
    for rank, row in enumerate(ranked, start=1):
        row[out_key] = rank
        row[f"{out_key}_percentile_from_top"] = rank / len(rows)


def load_rows(judged_path: Path, strong_gemba_path: Path, peer_gemba_path: Path) -> list[dict[str, Any]]:
    judged = read_json(judged_path)["items"]
    strong = load_gemba_csv(strong_gemba_path, "strong")
    peer = load_gemba_csv(peer_gemba_path, "peer")
    rows = []
    for item in judged:
        panel = item["panel_adjudication"]
        calibration_id = item["calibration_id"]
        row = {
            "calibration_id": calibration_id,
            "passage_id": item["passage_id"],
            "model": item["model"],
            "collection": item.get("collection"),
            "risk_stratum": item["risk_stratum"],
            "novelty_band": item["novelty_band"],
            "pali": item["pali"],
            "sujato_reference": item["sujato_reference"],
            "candidate_translation": item["candidate_translation"],
            "candidate_from_recorded_failure": bool(item.get("candidate_from_recorded_failure")),
            "source_novelty_index": float(item["features"]["source_novelty_index"]),
            "preliminary_risk_score": float(item["features"]["preliminary_risk_score"]),
            "panel_primary_label": panel["panel_primary_label"],
            "panel_severity": panel["panel_severity"],
            "panel_label_simplified": panel_label(item),
            "panel_is_error": bool(panel["is_error"]),
            "panel_is_major": bool(panel["is_major_error"]),
            "panel_unanimous_primary": bool(panel["unanimous_primary_label"]),
            "panel_severity_disagreement": bool(panel["severity_disagreement"]),
            **strong[calibration_id],
            **peer[calibration_id],
        }
        row["strong_peer_gemba_risk_gap"] = abs(row["strong_gemba_mean_risk"] - row["peer_gemba_mean_risk"])
        rows.append(row)
    add_ranks(rows, "strong_gemba_mean_risk", "strong_gemba_rank")
    add_ranks(rows, "peer_gemba_mean_risk", "peer_gemba_rank")
    for row in rows:
        row["strong_gemba_top20"] = row["strong_gemba_rank"] <= math.ceil(STRONG_TOP_SHARE * len(rows))
        row["peer_gemba_top20"] = row["peer_gemba_rank"] <= math.ceil(STRONG_TOP_SHARE * len(rows))
        row["strong_gemba_low_risk"] = row["strong_gemba_rank"] > math.ceil(LOW_RISK_AFTER_SHARE * len(rows))
        row["strong_peer_top20_disagreement"] = row["strong_gemba_top20"] != row["peer_gemba_top20"]
    return rows


def stratified_sample(
    rows: list[dict[str, Any]],
    target: int,
    used: set[str],
    rng: random.Random,
    group_name: str,
    predicate: Callable[[dict[str, Any]], bool],
    prefer_key: Callable[[dict[str, Any]], Any] | None = None,
) -> list[dict[str, Any]]:
    candidates = [row for row in rows if row["calibration_id"] not in used and predicate(row)]
    if len(candidates) < target:
        raise RuntimeError(f"Group {group_name} needs {target} items but only has {len(candidates)} candidates")

    if prefer_key is not None:
        ordered = sorted(candidates, key=lambda row: (prefer_key(row), stable_digest(group_name, row["calibration_id"])), reverse=True)
        selected = ordered[:target]
    else:
        buckets: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
        for row in candidates:
            buckets[(row["model"], row["panel_label_simplified"])].append(row)
        for bucket in buckets.values():
            rng.shuffle(bucket)

        selected = []
        bucket_keys = sorted(buckets, key=lambda key: (key[0], key[1]))
        while len(selected) < target and bucket_keys:
            progressed = False
            for key in list(bucket_keys):
                bucket = buckets[key]
                if bucket:
                    selected.append(bucket.pop())
                    progressed = True
                    if len(selected) == target:
                        break
                else:
                    bucket_keys.remove(key)
            if not progressed:
                break
        if len(selected) < target:
            remaining_ids = {row["calibration_id"] for row in selected}
            remaining = [row for row in candidates if row["calibration_id"] not in remaining_ids]
            rng.shuffle(remaining)
            selected.extend(remaining[: target - len(selected)])

    for row in selected:
        used.add(row["calibration_id"])
        row["human_anchor_sampling_group"] = group_name
    return selected


def build_sample(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rng = random.Random(SEED)
    used: set[str] = set()
    selected: list[dict[str, Any]] = []

    predicates: dict[str, Callable[[dict[str, Any]], bool]] = {
        "strong_gemba_high_panel_major": lambda row: row["strong_gemba_top20"] and row["panel_is_major"],
        "strong_gemba_high_panel_valid_or_minor": lambda row: row["strong_gemba_top20"] and not row["panel_is_major"],
        "outside_strong_gemba_top20_panel_error": lambda row: (not row["strong_gemba_top20"]) and row["panel_is_error"],
        "strong_gemba_low_panel_valid": lambda row: row["strong_gemba_low_risk"] and not row["panel_is_error"],
        "strong_peer_gemba_disagreement": lambda row: row["strong_peer_top20_disagreement"],
        "high_novelty_low_strong_gemba": lambda row: row["novelty_band"] == "high" and row["strong_gemba_low_risk"],
        "random_stratified_controls": lambda row: True,
    }
    prefer_keys: dict[str, Callable[[dict[str, Any]], Any] | None] = {
        "strong_gemba_high_panel_major": lambda row: row["strong_gemba_mean_risk"],
        "strong_gemba_high_panel_valid_or_minor": lambda row: row["strong_gemba_mean_risk"],
        "outside_strong_gemba_top20_panel_error": lambda row: -row["strong_gemba_rank"],
        "strong_gemba_low_panel_valid": lambda row: row["strong_gemba_rank"],
        "strong_peer_gemba_disagreement": lambda row: row["strong_peer_gemba_risk_gap"],
        "high_novelty_low_strong_gemba": lambda row: row["source_novelty_index"],
        "random_stratified_controls": None,
    }

    for group_name, target, _label in GROUP_TARGETS:
        group_rows = stratified_sample(
            rows=rows,
            target=target,
            used=used,
            rng=rng,
            group_name=group_name,
            predicate=predicates[group_name],
            prefer_key=prefer_keys[group_name],
        )
        selected.extend(group_rows)

    selected.sort(key=lambda row: stable_digest("author-anchor-order", row["calibration_id"]))
    return selected


def author_item(row: dict[str, Any], index: int) -> dict[str, Any]:
    return {
        "anchor_id": f"HA-{index:04d}",
        "calibration_id": row["calibration_id"],
        "passage_id": row["passage_id"],
        "pali_source": row["pali"],
        "sujato_reference_translation": row["sujato_reference"],
        "candidate_translation": row["candidate_translation"],
        "author_adjudication": {
            "primary_label": None,
            "severity": None,
            "error_categories": [],
        },
    }


def write_manifest(path: Path, selected: list[dict[str, Any]]) -> None:
    fields = [
        "anchor_id",
        "calibration_id",
        "passage_id",
        "model",
        "collection",
        "human_anchor_sampling_group",
        "risk_stratum",
        "novelty_band",
        "panel_label_simplified",
        "panel_primary_label",
        "panel_severity",
        "panel_is_error",
        "panel_is_major",
        "panel_unanimous_primary",
        "panel_severity_disagreement",
        "strong_gemba_mean_score",
        "strong_gemba_mean_risk",
        "strong_gemba_min_score",
        "strong_gemba_score_range",
        "strong_gemba_rank",
        "peer_gemba_mean_score",
        "peer_gemba_mean_risk",
        "peer_gemba_min_score",
        "peer_gemba_score_range",
        "peer_gemba_rank",
        "strong_peer_gemba_risk_gap",
        "source_novelty_index",
        "preliminary_risk_score",
        "candidate_from_recorded_failure",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for index, row in enumerate(selected, start=1):
            out = {field: row.get(field) for field in fields}
            out["anchor_id"] = f"HA-{index:04d}"
            writer.writerow(out)


def summarize(selected: list[dict[str, Any]], all_rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_group = Counter(row["human_anchor_sampling_group"] for row in selected)
    by_model = Counter(row["model"] for row in selected)
    by_panel_label = Counter(row["panel_label_simplified"] for row in selected)
    by_novelty = Counter(row["novelty_band"] for row in selected)
    by_risk = Counter(row["risk_stratum"] for row in selected)
    return {
        "created_at": datetime.now().isoformat(),
        "seed": SEED,
        "source_population_items": len(all_rows),
        "selected_items": len(selected),
        "group_counts": dict(by_group),
        "model_counts": dict(by_model),
        "panel_label_counts": dict(by_panel_label),
        "novelty_band_counts": dict(by_novelty),
        "risk_stratum_counts": dict(by_risk),
        "strong_gemba_top20_count": sum(row["strong_gemba_top20"] for row in selected),
        "peer_gemba_top20_count": sum(row["peer_gemba_top20"] for row in selected),
        "strong_peer_top20_disagreement_count": sum(row["strong_peer_top20_disagreement"] for row in selected),
    }


def main() -> None:
    rows = load_rows(DEFAULT_JUDGED, DEFAULT_STRONG_GEMBA, DEFAULT_PEER_GEMBA)
    selected = build_sample(rows)
    if len(selected) != 500:
        raise RuntimeError(f"Expected 500 selected items, got {len(selected)}")
    if len({row["calibration_id"] for row in selected}) != len(selected):
        raise RuntimeError("Duplicate calibration_id in selected sample")

    items = [author_item(row, index) for index, row in enumerate(selected, start=1)]
    output = {
        "metadata": {
            "created_at": datetime.now().isoformat(),
            "file_role": "blinded_author_adjudication_set",
            "item_count": len(items),
            "seed": SEED,
            "instructions": AUTHOR_INSTRUCTIONS,
            "sampling_note": (
                "This file is intentionally blinded. Per-item model identity, "
                "GEMBA scores, LLM panel labels, and sampling groups are stored "
                "only in author_anchor_500_manifest.csv for later analysis."
            ),
        },
        "items": items,
    }
    write_json(DEFAULT_OUT_JSON, output)
    write_manifest(DEFAULT_MANIFEST, selected)
    summary = summarize(selected, rows)
    write_json(DEFAULT_SUMMARY, summary)
    print(f"Wrote {DEFAULT_OUT_JSON}")
    print(f"Wrote {DEFAULT_MANIFEST}")
    print(f"Wrote {DEFAULT_SUMMARY}")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Build the final Sujato-only test corpus from the novelty profile."""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
BILARA_ROOT = PACKAGE_ROOT / "bilara-data"
PALI_ROOT = BILARA_ROOT / "pali" / "sutta"
SUJATO_ROOT = BILARA_ROOT / "sujato" / "sutta"
OUTPUT_DIR = Path(__file__).resolve().parent
PROFILE = OUTPUT_DIR / "sujato_corpus_novelty_profile.json"


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def passage_id_from_segment_id(segment_id: str) -> str:
    if "." not in segment_id:
        return segment_id
    return segment_id.rsplit(".", 1)[0]


def find_sujato_file(pali_file: Path) -> Path | None:
    relative = pali_file.relative_to(PALI_ROOT)
    stem = pali_file.name.replace("_root-pli-ms.json", "_translation-en-sujato.json")
    candidate = SUJATO_ROOT / relative.parent / stem
    return candidate if candidate.exists() else None


def compute_segment_completeness() -> dict[str, dict]:
    counts: dict[str, Counter] = {}
    for pali_file in sorted(PALI_ROOT.rglob("*_root-pli-ms.json")):
        pali = load_json(pali_file)
        sujato_file = find_sujato_file(pali_file)
        sujato_keys = set(load_json(sujato_file)) if sujato_file else set()
        for segment_id in pali:
            passage_id = passage_id_from_segment_id(segment_id)
            if passage_id not in counts:
                counts[passage_id] = Counter()
            counts[passage_id]["pali_segment_count"] += 1
            if segment_id in sujato_keys:
                counts[passage_id]["sujato_segment_count"] += 1
            else:
                counts[passage_id]["missing_sujato_segment_count"] += 1
    return {
        passage_id: {
            "pali_segment_count": counter["pali_segment_count"],
            "sujato_segment_count": counter["sujato_segment_count"],
            "missing_sujato_segment_count": counter["missing_sujato_segment_count"],
            "complete_sujato_segments": counter["missing_sujato_segment_count"] == 0,
        }
        for passage_id, counter in counts.items()
    }


def main() -> None:
    profile = load_json(PROFILE)
    passages = profile["passages"]
    completeness = compute_segment_completeness()

    final_passages = []
    rejection_counts = Counter()
    for passage in passages:
        passage_id = passage["passage_id"]
        complete = completeness.get(passage_id, {}).get("complete_sujato_segments", False)
        missing = completeness.get(passage_id, {}).get("missing_sujato_segment_count", 0)
        pali_chars = max(1, int(passage["pali_char_count"]))
        sujato_chars = max(1, int(passage["sujato_char_count"]))
        char_ratio = sujato_chars / pali_chars
        content_token_count = int(passage["pali_content_token_count"])
        enriched = {
            **passage,
            "pali_segment_count_in_root": completeness.get(passage_id, {}).get("pali_segment_count", 0),
            "sujato_segment_count_in_translation": completeness.get(passage_id, {}).get("sujato_segment_count", 0),
            "missing_sujato_segment_count": missing,
            "complete_sujato_segments": complete,
            "sujato_pali_char_ratio": char_ratio,
        }
        failed = False
        if content_token_count < 10:
            rejection_counts["under_10_content_tokens"] += 1
            failed = True
        if not complete:
            rejection_counts["incomplete_sujato_segments"] += 1
            failed = True
        if not (0.5 <= char_ratio <= 2.0):
            rejection_counts["sujato_pali_char_ratio_outside_0_5_to_2_0"] += 1
            failed = True
        if not failed:
            final_passages.append(enriched)

    band_summary = {}
    for band in ["low", "middle", "high"]:
        rows = [row for row in final_passages if row["novelty_band"] == band]
        band_summary[band] = {
            "passages": len(rows),
            "segments": sum(int(row["segment_count"]) for row in rows),
            "pali_chars": sum(int(row["pali_char_count"]) for row in rows),
            "sujato_chars": sum(int(row["sujato_char_count"]) for row in rows),
            "novelty_min": min((row["source_novelty_index"] for row in rows), default=None),
            "novelty_max": max((row["source_novelty_index"] for row in rows), default=None),
        }

    summary = {
        "source_profile": str(PROFILE),
        "final_filter_rules": [
            "passage id does not end in :0; inherited from source profile",
            "Pali and Sujato passage text are non-empty; inherited from source profile",
            "at least 10 normalized Pali content-word tokens",
            "all Pali segment ids in the passage have corresponding Sujato segment ids",
            "0.5 <= Sujato/Pali character ratio <= 2.0",
        ],
        "profile_passages": len(passages),
        "final_passages": len(final_passages),
        "final_segments": sum(int(row["segment_count"]) for row in final_passages),
        "retained_fraction_of_profile_passages": len(final_passages) / len(passages) if passages else 0.0,
        "nonexclusive_rejection_counts": dict(sorted(rejection_counts.items())),
        "band_summary": band_summary,
    }

    out_json = OUTPUT_DIR / "final_sujato_test_corpus.json"
    out_csv = OUTPUT_DIR / "final_sujato_test_corpus.csv"
    out_summary = OUTPUT_DIR / "final_sujato_test_corpus_summary.json"
    out_json.write_text(
        json.dumps({"summary": summary, "passages": final_passages}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    out_summary.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    headers = [
        "passage_id",
        "novelty_band",
        "source_novelty_index",
        "source_rarity_content_df10",
        "source_rarity_char5_df3",
        "repeated_formula_count",
        "top5_source_neighborhood_density",
        "top20_source_neighborhood_density",
        "segment_count",
        "pali_char_count",
        "sujato_char_count",
        "sujato_pali_char_ratio",
        "pali_content_token_count",
        "missing_sujato_segment_count",
    ]
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        writer.writeheader()
        for passage in final_passages:
            writer.writerow({key: passage[key] for key in headers})

    print("Final Sujato test corpus")
    print(f"  passages: {summary['final_passages']}")
    print(f"  segments:  {summary['final_segments']}")
    print(f"  retained from non-title profile: {summary['retained_fraction_of_profile_passages']:.1%}")
    print("\nBy novelty band:")
    for band, row in band_summary.items():
        print(f"  {band:6s} passages={row['passages']:5d} segments={row['segments']:6d}")
    print(f"\nWrote {out_json}")
    print(f"Wrote {out_csv}")
    print(f"Wrote {out_summary}")


if __name__ == "__main__":
    main()

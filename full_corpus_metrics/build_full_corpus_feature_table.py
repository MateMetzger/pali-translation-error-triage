#!/usr/bin/env python3
"""Build full-corpus no-reference feature table from translations and embeddings."""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sqlite3
import sys
from array import array
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

try:
    import numpy as np
except ImportError:
    print("Error: numpy is not installed")
    sys.exit(1)


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CORPUS = PACKAGE_ROOT / "corpus_sampling" / "final_sujato_test_corpus.json"
DEFAULT_TRANSLATION_DIR = PACKAGE_ROOT / "translation" / "outputs"
DEFAULT_EMBEDDINGS = PACKAGE_ROOT / "embeddings" / "final_corpus_embeddings.sqlite"
DEFAULT_OUTPUT_JSON = Path(__file__).resolve().parent / "full_corpus_features.json"
DEFAULT_OUTPUT_CSV = Path(__file__).resolve().parent / "full_corpus_features.csv"
DEFAULT_EMBEDDING_MODEL = "google/gemini-embedding-2-preview"
PEER_DISPERSION_FLOOR = 0.01

TRANSLATION_FILES = {
    "deepseek": "deepseek-deepseek-v4-pro_reasoning-none.json",
    "qwen": "qwen-qwen3.6-plus_reasoning-none.json",
    "grok": "x-ai-grok-4.3_reasoning-none.json",
}

PALI_DIACRITICS = set("āīūḍḷṃṁṅñṇṭĀĪŪḌḶṂṄÑṆṬ")
ENGLISH_FUNCTION_WORDS = {
    "the",
    "and",
    "to",
    "of",
    "in",
    "that",
    "is",
    "was",
    "were",
    "with",
    "for",
    "as",
    "this",
    "they",
    "he",
    "she",
    "it",
    "not",
    "are",
    "be",
    "a",
    "an",
    "on",
    "by",
    "from",
    "or",
    "but",
    "when",
    "what",
    "who",
}


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def normalize_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[\W_]+", " ", text, flags=re.UNICODE)
    return re.sub(r"\s+", " ", text).strip()


def word_tokens(text: str) -> list[str]:
    return re.findall(r"[a-zāīūḍḷṃṁṅñṇṭ]+", text.lower(), flags=re.UNICODE)


def hard_anomaly_flags(source: str, translation: str | None, failure_type: str | None) -> dict[str, Any]:
    if failure_type:
        return {
            "hard_anomaly": True,
            "hard_anomaly_reasons": [failure_type],
            "source_copy_like": failure_type == "source_copy_failure",
            "empty_or_short": False,
            "length_anomaly": False,
            "prompt_contamination": False,
        }
    if translation is None:
        return {
            "hard_anomaly": True,
            "hard_anomaly_reasons": ["missing_translation"],
            "source_copy_like": False,
            "empty_or_short": False,
            "length_anomaly": False,
            "prompt_contamination": False,
        }

    reasons: list[str] = []
    stripped = translation.strip()
    empty_or_short = len(stripped) < 20
    if empty_or_short:
        reasons.append("empty_or_short")

    src_norm = normalize_text(source)
    tr_norm = normalize_text(translation)
    source_copy_like = bool(src_norm and tr_norm and (src_norm == tr_norm))
    tokens = word_tokens(translation)
    source_tokens = set(word_tokens(source))
    candidate_tokens = set(tokens)
    overlap = len(source_tokens & candidate_tokens) / max(1, len(candidate_tokens))
    english_rate = sum(1 for token in tokens if token in ENGLISH_FUNCTION_WORDS) / max(1, len(tokens))
    diacritics = sum(1 for ch in translation if ch in PALI_DIACRITICS)
    if not source_copy_like and diacritics >= 3 and overlap >= 0.65 and english_rate < 0.18:
        source_copy_like = True
    if source_copy_like:
        reasons.append("source_copy_like")

    length_ratio = len(stripped) / max(1, len(source))
    length_anomaly = length_ratio < 0.2 or length_ratio > 4.0
    if length_anomaly:
        reasons.append("length_anomaly")

    lower = stripped.lower()
    prompt_contamination = any(
        marker in lower
        for marker in [
            "translate the following",
            "pali passage",
            "output only",
            "as an ai",
            "json object",
        ]
    )
    if prompt_contamination:
        reasons.append("prompt_contamination")

    return {
        "hard_anomaly": bool(reasons),
        "hard_anomaly_reasons": reasons,
        "source_copy_like": source_copy_like,
        "empty_or_short": empty_or_short,
        "length_anomaly": length_anomaly,
        "prompt_contamination": prompt_contamination,
    }


def load_translation_file(path: Path) -> tuple[dict[str, str], dict[str, dict[str, Any]]]:
    data = read_json(path)
    translations = {str(k): str(v) for k, v in data.get("translations", {}).items()}
    failures: dict[str, dict[str, Any]] = {}
    for failure in data.get("translation_failures", []):
        if not isinstance(failure, dict):
            continue
        passage_id = failure.get("passage_id")
        if isinstance(passage_id, str):
            failures[passage_id] = failure
    return translations, failures


def blob_to_unit_vector(blob: bytes, dim: int) -> np.ndarray:
    vec = array("f")
    vec.frombytes(blob)
    if len(vec) != dim:
        raise RuntimeError(f"Vector blob length mismatch: expected {dim}, got {len(vec)}")
    arr = np.asarray(vec, dtype=np.float32)
    norm = float(np.linalg.norm(arr))
    if not math.isfinite(norm) or norm <= 0:
        raise RuntimeError("Bad embedding vector norm")
    return arr / (norm + 1e-10)


class EmbeddingStore:
    def __init__(self, db_path: Path, embedding_model: str):
        self.embedding_model = embedding_model
        self.conn = sqlite3.connect(db_path)
        self.conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_embeddings_model_passage "
            "ON embeddings(embedding_model, passage_id)"
        )

    def count(self) -> int:
        return int(
            self.conn.execute(
                "SELECT COUNT(*) FROM embeddings WHERE embedding_model = ?",
                (self.embedding_model,),
            ).fetchone()[0]
        )

    def passage_embeddings(self, passage_id: str) -> dict[str, np.ndarray]:
        rows = self.conn.execute(
            """
            SELECT item_key, dim, vector_f32
            FROM embeddings
            WHERE embedding_model = ? AND passage_id = ?
            """,
            (self.embedding_model, passage_id),
        ).fetchall()
        result: dict[str, np.ndarray] = {}
        for item_key, dim, blob in rows:
            result[str(item_key)] = blob_to_unit_vector(blob, int(dim))
        return result

    def close(self) -> None:
        self.conn.close()


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b))


def cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
    return 1.0 - cosine_similarity(a, b)


def unit_vector(vector: np.ndarray) -> np.ndarray:
    return vector / (np.linalg.norm(vector) + 1e-10)


def summarize(values: list[float]) -> dict[str, float | int | None]:
    clean = [v for v in values if v is not None and math.isfinite(v)]
    if not clean:
        return {"n": 0, "mean": None, "median": None, "min": None, "max": None, "q25": None, "q75": None}
    arr = np.asarray(clean, dtype=np.float64)
    return {
        "n": int(arr.size),
        "mean": float(arr.mean()),
        "median": float(np.median(arr)),
        "min": float(arr.min()),
        "max": float(arr.max()),
        "q25": float(np.quantile(arr, 0.25)),
        "q75": float(np.quantile(arr, 0.75)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build full-corpus no-reference feature table.")
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    parser.add_argument("--translation-dir", type=Path, default=DEFAULT_TRANSLATION_DIR)
    parser.add_argument("--embeddings", type=Path, default=DEFAULT_EMBEDDINGS)
    parser.add_argument("--embedding-model", default=DEFAULT_EMBEDDING_MODEL)
    parser.add_argument("--output-json", type=Path, default=DEFAULT_OUTPUT_JSON)
    parser.add_argument("--output-csv", type=Path, default=DEFAULT_OUTPUT_CSV)
    args = parser.parse_args()

    corpus_data = read_json(args.corpus)
    passages = corpus_data["passages"]
    by_id = {item["passage_id"]: item for item in passages}
    passage_ids = [item["passage_id"] for item in passages]
    print(f"Loaded corpus passages: {len(passage_ids):,}")

    translations = {}
    failures = {}
    for model, filename in TRANSLATION_FILES.items():
        translations[model], failures[model] = load_translation_file(args.translation_dir / filename)
        print(
            f"Loaded {model}: {len(translations[model]):,} translations, "
            f"{len(failures[model]):,} recorded failures"
        )

    print(f"Opening embeddings from {args.embeddings} ...")
    embedding_store = EmbeddingStore(args.embeddings, args.embedding_model)
    print(f"Available embeddings for model: {embedding_store.count():,}")

    records: list[dict[str, Any]] = []
    metric_values = defaultdict(list)
    model_counts = defaultdict(int)
    anomaly_counts = defaultdict(int)

    for passage_index, passage_id in enumerate(passage_ids, start=1):
        item = by_id[passage_id]
        passage_embeddings = embedding_store.passage_embeddings(passage_id)
        source_embedding = passage_embeddings[f"pali:{passage_id}"]
        sujato_embedding = passage_embeddings[f"sujato:{passage_id}"]

        model_embeddings: dict[str, np.ndarray] = {}
        for model in TRANSLATION_FILES:
            key = f"{model}:{passage_id}"
            if key not in passage_embeddings:
                raise RuntimeError(f"Missing embedding for {key}")
            model_embeddings[model] = passage_embeddings[key]

        for model in TRANSLATION_FILES:
            failure = failures[model].get(passage_id)
            failure_type = failure.get("failure_type") if failure else None
            translation = translations[model].get(passage_id)
            candidate_embedding = model_embeddings[model]
            peer_models = [peer for peer in TRANSLATION_FILES if peer != model]
            peer_embeddings = [model_embeddings[peer] for peer in peer_models]
            peer_centroid = unit_vector(np.mean(peer_embeddings, axis=0))

            candidate_distance_to_peer_centroid = cosine_distance(candidate_embedding, peer_centroid)
            peer_distances_to_centroid = [cosine_distance(peer_embedding, peer_centroid) for peer_embedding in peer_embeddings]
            peer_dispersion = float(np.mean(peer_distances_to_centroid))
            normalized_peer_centroid_drift = candidate_distance_to_peer_centroid / max(
                peer_dispersion, PEER_DISPERSION_FLOOR
            )
            peer_similarities = [cosine_similarity(candidate_embedding, peer_embedding) for peer_embedding in peer_embeddings]

            source_candidate_distance = cosine_distance(source_embedding, candidate_embedding)
            sujato_candidate_distance = cosine_distance(sujato_embedding, candidate_embedding)
            source_sujato_distance = cosine_distance(source_embedding, sujato_embedding)

            text_for_length = translation
            if text_for_length is None and failure:
                text_for_length = failure.get("last_candidate_excerpt") or failure.get("pali_excerpt")
            text_for_length = str(text_for_length or "")
            length_ratio_source = len(text_for_length.strip()) / max(1, len(item["pali"]))
            length_ratio_sujato = len(text_for_length.strip()) / max(1, len(item["sujato"]))
            anomaly = hard_anomaly_flags(item["pali"], translation, failure_type)

            record = {
                "passage_id": passage_id,
                "model": model,
                "collection": item["collection"],
                "novelty_band": item["novelty_band"],
                "segment_count": item["segment_count"],
                "pali_char_count": item["pali_char_count"],
                "sujato_char_count": item["sujato_char_count"],
                "pali_content_token_count": item["pali_content_token_count"],
                "source_rarity_content_df10": item["source_rarity_content_df10"],
                "source_rarity_char5_df3": item["source_rarity_char5_df3"],
                "repeated_formula_count": item["repeated_formula_count"],
                "top5_source_neighborhood_density": item["top5_source_neighborhood_density"],
                "top20_source_neighborhood_density": item["top20_source_neighborhood_density"],
                "source_novelty_index": item["source_novelty_index"],
                "is_translation_failure": bool(failure_type),
                "failure_type": failure_type or "",
                "hard_anomaly": anomaly["hard_anomaly"],
                "hard_anomaly_reasons": anomaly["hard_anomaly_reasons"],
                "source_copy_like": anomaly["source_copy_like"],
                "empty_or_short": anomaly["empty_or_short"],
                "length_anomaly": anomaly["length_anomaly"],
                "prompt_contamination": anomaly["prompt_contamination"],
                "translation_char_count": len(text_for_length.strip()),
                "length_ratio_source": length_ratio_source,
                "length_ratio_sujato": length_ratio_sujato,
                "source_candidate_distance": source_candidate_distance,
                "source_sujato_distance": source_sujato_distance,
                "sujato_candidate_distance": sujato_candidate_distance,
                "candidate_distance_to_peer_centroid": candidate_distance_to_peer_centroid,
                "peer_dispersion": peer_dispersion,
                "peer_dispersion_floor": PEER_DISPERSION_FLOOR,
                "normalized_peer_centroid_drift": normalized_peer_centroid_drift,
                "candidate_similarity_to_closest_peer": max(peer_similarities),
                "candidate_similarity_to_farthest_peer": min(peer_similarities),
                "peer_models": peer_models,
            }
            records.append(record)
            model_counts[model] += 1
            if anomaly["hard_anomaly"]:
                anomaly_counts[model] += 1
            for metric in [
                "source_candidate_distance",
                "sujato_candidate_distance",
                "candidate_distance_to_peer_centroid",
                "normalized_peer_centroid_drift",
                "length_ratio_source",
            ]:
                metric_values[(model, metric)].append(record[metric])

        if passage_index % 2000 == 0:
            print(f"Processed {passage_index:,}/{len(passage_ids):,} passages")

    embedding_store.close()

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)

    summary = {
        "metadata": {
            "created_at": datetime.now().isoformat(),
            "corpus": str(args.corpus),
            "translation_dir": str(args.translation_dir),
            "embedding_db": str(args.embeddings),
            "embedding_model": args.embedding_model,
            "passages": len(passage_ids),
            "records": len(records),
            "models": sorted(TRANSLATION_FILES),
            "notes": [
                "No-reference features include source-candidate distance and peer-centroid drift.",
                "Raw candidate distance to peer centroid is the primary peer-consensus feature.",
                f"Normalized peer-centroid drift uses a denominator floor of {PEER_DISPERSION_FLOOR} because only two peer translations are available and their dispersion can approach zero.",
                "Sujato-candidate distance is included for calibration/analysis, not for no-reference inference.",
                "Grok source-copy failures are retained as failure-candidate embeddings and marked by hard_anomaly.",
            ],
        },
        "model_counts": dict(model_counts),
        "hard_anomaly_counts": dict(anomaly_counts),
        "metric_summary_by_model": {
            f"{model}:{metric}": summarize(values)
            for (model, metric), values in sorted(metric_values.items())
        },
        "records": records,
    }

    args.output_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with args.output_csv.open("w", encoding="utf-8", newline="") as f:
        fieldnames = [
            key
            for key in records[0].keys()
            if key not in {"hard_anomaly_reasons", "peer_models"}
        ] + ["hard_anomaly_reasons", "peer_models"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for record in records:
            row = dict(record)
            row["hard_anomaly_reasons"] = ";".join(record["hard_anomaly_reasons"])
            row["peer_models"] = ";".join(record["peer_models"])
            writer.writerow(row)

    print("\nDone.")
    print(f"Records: {len(records):,}")
    print(f"Hard anomalies: {sum(anomaly_counts.values()):,} ({dict(anomaly_counts)})")
    print(f"Wrote {args.output_json}")
    print(f"Wrote {args.output_csv}")


if __name__ == "__main__":
    main()

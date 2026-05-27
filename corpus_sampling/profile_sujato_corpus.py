#!/usr/bin/env python3
"""Build passage-level Sujato-aligned corpus and novelty/rarity bands."""

from __future__ import annotations

import csv
import json
import math
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.sparse import issparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
BILARA_ROOT = PACKAGE_ROOT / "bilara-data"
PALI_ROOT = BILARA_ROOT / "pali" / "sutta"
SUJATO_ROOT = BILARA_ROOT / "sujato" / "sutta"
OUTPUT_DIR = Path(__file__).resolve().parent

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


def load_json(path: Path) -> dict[str, str]:
    return json.loads(path.read_text(encoding="utf-8"))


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


def segment_sort_key(segment_id: str) -> tuple:
    parts = re.split(r"([0-9]+)", segment_id)
    return tuple(int(part) if part.isdigit() else part for part in parts)


def passage_id_from_segment_id(segment_id: str) -> str:
    if "." not in segment_id:
        return segment_id
    return segment_id.rsplit(".", 1)[0]


def is_title_passage(passage_id: str) -> bool:
    return passage_id.endswith(":0")


def find_sujato_file(pali_file: Path) -> Path | None:
    relative = pali_file.relative_to(PALI_ROOT)
    stem = pali_file.name.replace("_root-pli-ms.json", "_translation-en-sujato.json")
    candidate = SUJATO_ROOT / relative.parent / stem
    return candidate if candidate.exists() else None


def load_aligned_segments() -> tuple[list[dict], dict]:
    records = []
    stats = Counter()
    for pali_file in sorted(PALI_ROOT.rglob("*_root-pli-ms.json")):
        stats["pali_files"] += 1
        sujato_file = find_sujato_file(pali_file)
        if sujato_file is None:
            stats["missing_sujato_files"] += 1
            continue
        stats["matched_files"] += 1
        pali = load_json(pali_file)
        sujato = load_json(sujato_file)
        common_keys = sorted(set(pali) & set(sujato), key=segment_sort_key)
        stats["pali_segments"] += len(pali)
        stats["sujato_segments"] += len(sujato)
        stats["aligned_segments"] += len(common_keys)
        stats["missing_sujato_segments"] += len(set(pali) - set(sujato))
        for key in common_keys:
            passage_id = passage_id_from_segment_id(key)
            records.append(
                {
                    "segment_id": key,
                    "passage_id": passage_id,
                    "pali": pali[key],
                    "sujato": sujato[key],
                    "collection": key.split(":", 1)[0],
                }
            )
    return records, dict(stats)


def build_passages(segments: list[dict]) -> list[dict]:
    grouped = defaultdict(list)
    for segment in segments:
        grouped[segment["passage_id"]].append(segment)

    passages = []
    for passage_id, rows in grouped.items():
        rows = sorted(rows, key=lambda row: segment_sort_key(row["segment_id"]))
        pali = "".join(row["pali"] for row in rows).strip()
        sujato = "".join(row["sujato"] for row in rows).strip()
        passages.append(
            {
                "passage_id": passage_id,
                "segment_ids": [row["segment_id"] for row in rows],
                "segment_count": len(rows),
                "pali": pali,
                "sujato": sujato,
                "collection": passage_id.split(":", 1)[0],
                "is_title_passage": is_title_passage(passage_id),
                "pali_char_count": len(pali),
                "sujato_char_count": len(sujato),
                "pali_content_token_count": len(content_tokens(pali)),
            }
        )
    return sorted(passages, key=lambda row: segment_sort_key(row["passage_id"]))


def document_frequency(passages: list[dict], tokenizer) -> Counter:
    df = Counter()
    for passage in passages:
        df.update(set(tokenizer(passage["pali"])))
    return df


def ngrams(tokens: list[str], n: int) -> set[tuple[str, ...]]:
    if len(tokens) < n:
        return set()
    return {tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


def formula_counts(passages: list[dict], min_df: int = 4, max_df: int = 80) -> dict[str, int]:
    per_passage = {}
    df = Counter()
    for passage in passages:
        tokens = word_tokens(passage["pali"])
        grams = set()
        for n in range(5, 11):
            grams.update(ngrams(tokens, n))
        per_passage[passage["passage_id"]] = grams
        df.update(grams)
    repeated = {gram for gram, count in df.items() if min_df <= count <= max_df}
    return {
        passage_id: sum(1 for gram in grams if gram in repeated)
        for passage_id, grams in per_passage.items()
    }


def top_neighbor_density(passages: list[dict], n_neighbors: int = 21) -> dict[str, dict]:
    texts = [passage["pali"] for passage in passages]
    vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), lowercase=True, min_df=3)
    matrix = vectorizer.fit_transform(texts)
    # Exact sparse nearest-neighbor search is too slow on the full Bilara corpus.
    # A 128-dimensional SVD projection preserves broad source-neighborhood density
    # well enough for stratification while keeping the profiling script practical.
    if matrix.shape[1] > 128 and len(passages) > 2000:
        matrix = TruncatedSVD(n_components=128, random_state=20260515).fit_transform(matrix)
        matrix = normalize(matrix)
    k = min(n_neighbors, len(passages))
    nn = NearestNeighbors(n_neighbors=k, metric="cosine", algorithm="brute")
    nn.fit(matrix)
    distances, _indices = nn.kneighbors(matrix, return_distance=True)
    result = {}
    for passage, row in zip(passages, distances):
        sims = 1.0 - row
        # The first neighbor is the item itself at similarity 1.
        others = sims[1:] if len(sims) > 1 else np.array([], dtype=np.float64)
        top5 = others[:5]
        top20 = others[:20]
        result[passage["passage_id"]] = {
            "top5_source_neighborhood_density": float(np.mean(top5)) if len(top5) else 0.0,
            "top20_source_neighborhood_density": float(np.mean(top20)) if len(top20) else 0.0,
        }
    return result


def zscore(values: list[float]) -> tuple[np.ndarray, float, float]:
    arr = np.array(values, dtype=np.float64)
    mean = float(arr.mean())
    std = float(arr.std(ddof=0)) or 1.0
    return (arr - mean) / std, mean, std


def assign_bands(passages: list[dict]) -> None:
    ordered = sorted(passages, key=lambda row: (row["source_novelty_index"], row["passage_id"]))
    n = len(ordered)
    for i, passage in enumerate(ordered):
        if i < n / 3:
            passage["novelty_band"] = "low"
        elif i < 2 * n / 3:
            passage["novelty_band"] = "middle"
        else:
            passage["novelty_band"] = "high"


def summarize_numeric(values: list[float]) -> dict:
    arr = np.array(values, dtype=np.float64)
    return {
        "n": int(arr.size),
        "mean": float(arr.mean()) if arr.size else 0.0,
        "median": float(np.median(arr)) if arr.size else 0.0,
        "min": float(arr.min()) if arr.size else 0.0,
        "max": float(arr.max()) if arr.size else 0.0,
        "q33": float(np.quantile(arr, 1 / 3)) if arr.size else 0.0,
        "q67": float(np.quantile(arr, 2 / 3)) if arr.size else 0.0,
    }


def main() -> None:
    segments, file_stats = load_aligned_segments()
    all_passages = build_passages(segments)
    eligible = [
        passage
        for passage in all_passages
        if not passage["is_title_passage"]
        and passage["pali"].strip()
        and passage["sujato"].strip()
        and passage["pali_content_token_count"] > 0
    ]

    content_df = document_frequency(eligible, content_tokens)
    char5_df = document_frequency(eligible, lambda text: char_ngrams(text, 5))
    formulas = formula_counts(eligible)
    neighborhoods = top_neighbor_density(eligible)

    content_rarity = []
    char5_rarity = []
    formulaicity = []
    neighborhood = []
    for passage in eligible:
        content = content_tokens(passage["pali"])
        char5 = char_ngrams(passage["pali"], 5)
        passage["source_rarity_content_df10"] = (
            sum(content_df[token] <= 10 for token in content) / len(content) if content else 0.0
        )
        passage["source_rarity_char5_df3"] = (
            sum(char5_df[token] <= 3 for token in char5) / len(char5) if char5 else 0.0
        )
        passage["repeated_formula_count"] = formulas[passage["passage_id"]]
        passage.update(neighborhoods[passage["passage_id"]])
        content_rarity.append(passage["source_rarity_content_df10"])
        char5_rarity.append(passage["source_rarity_char5_df3"])
        formulaicity.append(passage["repeated_formula_count"])
        neighborhood.append(passage["top5_source_neighborhood_density"])

    z_content, mean_content, std_content = zscore(content_rarity)
    z_char5, mean_char5, std_char5 = zscore(char5_rarity)
    z_formula, mean_formula, std_formula = zscore(formulaicity)
    z_neighborhood, mean_neighborhood, std_neighborhood = zscore(neighborhood)
    for i, passage in enumerate(eligible):
        passage["source_novelty_index"] = float(
            (z_content[i] + z_char5[i] - z_formula[i] - z_neighborhood[i]) / 4.0
        )

    assign_bands(eligible)

    band_summary = {}
    for band in ["low", "middle", "high"]:
        rows = [passage for passage in eligible if passage["novelty_band"] == band]
        band_summary[band] = {
            "passages": len(rows),
            "segments": sum(row["segment_count"] for row in rows),
            "pali_chars": sum(row["pali_char_count"] for row in rows),
            "sujato_chars": sum(row["sujato_char_count"] for row in rows),
            "novelty": summarize_numeric([row["source_novelty_index"] for row in rows]),
            "content_rarity_df10": summarize_numeric([row["source_rarity_content_df10"] for row in rows]),
            "char5_rarity_df3": summarize_numeric([row["source_rarity_char5_df3"] for row in rows]),
        }

    summary = {
        "file_stats": file_stats,
        "segment_definition": "Bilara JSON key, e.g. mn1:1.2",
        "passage_definition": "segment key with final dot component removed, e.g. mn1:1.2 -> mn1:1",
        "excluded_title_passages": "passage ids ending in :0, e.g. mn1:0",
        "all_passages_before_title_filter": len(all_passages),
        "eligible_passages": len(eligible),
        "eligible_segments": sum(row["segment_count"] for row in eligible),
        "excluded_title_passage_count": sum(row["is_title_passage"] for row in all_passages),
        "excluded_empty_or_zero_content_passage_count": len(all_passages)
        - sum(row["is_title_passage"] for row in all_passages)
        - len(eligible),
        "novelty_index_scaler": {
            "content_df10_mean": mean_content,
            "content_df10_std": std_content,
            "char5_df3_mean": mean_char5,
            "char5_df3_std": std_char5,
            "formula_count_mean": mean_formula,
            "formula_count_std": std_formula,
            "top5_neighborhood_mean": mean_neighborhood,
            "top5_neighborhood_std": std_neighborhood,
        },
        "band_summary": band_summary,
    }

    out_json = OUTPUT_DIR / "sujato_corpus_novelty_profile.json"
    out_csv = OUTPUT_DIR / "sujato_corpus_novelty_profile.csv"
    out_json.write_text(
        json.dumps({"summary": summary, "passages": eligible}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    with out_csv.open("w", encoding="utf-8", newline="") as f:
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
            "pali_content_token_count",
        ]
        writer = csv.DictWriter(f, fieldnames=headers)
        writer.writeheader()
        for passage in eligible:
            writer.writerow({key: passage[key] for key in headers})

    print("Sujato-aligned corpus profile")
    print(f"  matched files: {file_stats.get('matched_files', 0)}")
    print(f"  aligned segments: {file_stats.get('aligned_segments', 0)}")
    print(f"  passages before title filter: {len(all_passages)}")
    print(f"  eligible non-title passages: {len(eligible)}")
    print(f"  eligible segments: {summary['eligible_segments']}")
    print("\nNovelty bands:")
    for band in ["low", "middle", "high"]:
        row = band_summary[band]
        print(
            f"  {band:6s} passages={row['passages']:6d} "
            f"segments={row['segments']:7d} "
            f"novelty=[{row['novelty']['min']:.3f}, {row['novelty']['max']:.3f}] "
            f"median={row['novelty']['median']:.3f}"
        )
    print(f"\nWrote {out_json}")
    print(f"Wrote {out_csv}")


if __name__ == "__main__":
    main()

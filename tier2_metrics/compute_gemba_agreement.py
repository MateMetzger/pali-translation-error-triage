#!/usr/bin/env python3
"""Compute pairwise Spearman rank correlations between GEMBA scorers."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import spearmanr


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_STRONG = PACKAGE_ROOT / "tier2_metrics" / "gemba" / "calibration_3000_gemba_noref_scores.json"
DEFAULT_PEER = PACKAGE_ROOT / "tier2_metrics" / "gemba" / "calibration_3000_peer_gemba_noref_scores.json"
DEFAULT_OUT_JSON = PACKAGE_ROOT / "tier2_metrics" / "gemba_agreement_3000.json"
DEFAULT_OUT_MD = PACKAGE_ROOT / "tier2_metrics" / "gemba_agreement_3000.md"

DISPLAY_NAMES = {
    "openai/gpt-5.5": "GPT-5.5",
    "google/gemini-3.1-pro-preview": "Gemini 3.1 Pro",
    "anthropic/claude-sonnet-4.6": "Claude Sonnet 4.6",
    "deepseek/deepseek-v4-pro": "DeepSeek V4 Pro",
    "qwen/qwen3.6-plus": "Qwen3.6 Plus",
    "x-ai/grok-4.3": "Grok 4.3",
    "moonshotai/kimi-k2.6": "Kimi K2.6",
}

ORDER = [
    "openai/gpt-5.5",
    "google/gemini-3.1-pro-preview",
    "anthropic/claude-sonnet-4.6",
    "deepseek/deepseek-v4-pro",
    "qwen/qwen3.6-plus",
    "x-ai/grok-4.3",
    "moonshotai/kimi-k2.6",
]


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def collect_pairs(path: Path) -> dict[tuple[str, str], dict[str, Any]]:
    data = read_json(path)
    pairs: dict[tuple[str, str], dict[str, list[float]]] = defaultdict(lambda: {"x": [], "y": []})
    scorer_counts: dict[str, int] = defaultdict(int)
    for item in data["items"]:
        scores = item["gemba_scores"]
        for scorer in scores:
            scorer_counts[scorer] += 1
        for a, b in combinations(sorted(scores), 2):
            pairs[(a, b)]["x"].append(float(scores[a]))
            pairs[(a, b)]["y"].append(float(scores[b]))
    out: dict[tuple[str, str], dict[str, Any]] = {}
    for pair, values in pairs.items():
        rho = float(spearmanr(values["x"], values["y"]).correlation)
        out[pair] = {"rho": rho, "n": len(values["x"])}
    for scorer, n in scorer_counts.items():
        out[(scorer, scorer)] = {"rho": 1.0, "n": n}
    return out


def combined_matrix(strong_pairs: dict[tuple[str, str], dict[str, Any]], peer_pairs: dict[tuple[str, str], dict[str, Any]]) -> dict[str, Any]:
    pair_data = {}
    for panel, pairs in [("strong", strong_pairs), ("peer", peer_pairs)]:
        for (a, b), stats in pairs.items():
            pair_data[f"{a}|||{b}"] = {"panel": panel, **stats}
            if a != b:
                pair_data[f"{b}|||{a}"] = {"panel": panel, **stats}
    matrix = []
    for row in ORDER:
        row_cells = []
        for col in ORDER:
            cell = pair_data.get(f"{row}|||{col}")
            row_cells.append(cell)
        matrix.append({"evaluator": row, "cells": row_cells})
    return {
        "evaluator_order": ORDER,
        "display_names": DISPLAY_NAMES,
        "matrix": matrix,
        "pairs": pair_data,
    }


def write_markdown(path: Path, data: dict[str, Any]) -> None:
    names = data["display_names"]
    order = data["evaluator_order"]
    lookup = data["pairs"]
    lines = [
        "# GEMBA Inter-Evaluator Rank Consistency",
        "",
        "Each cell reports Spearman's rho, with the number of co-rated calibration items in parentheses.",
        "Blank cells indicate evaluator pairs that did not belong to the same GEMBA scoring panel.",
        "",
        "| Evaluator | " + " | ".join(names[e] for e in order) + " |",
        "|---" + "|---:" * len(order) + "|",
    ]
    for row in order:
        cells = []
        for col in order:
            cell = lookup.get(f"{row}|||{col}")
            if not cell:
                cells.append("")
            else:
                cells.append(f"{cell['rho']:.3f}<br>({cell['n']:,})")
        lines.append("| " + names[row] + " | " + " | ".join(cells) + " |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute GEMBA scorer Spearman agreement matrix.")
    parser.add_argument("--strong", type=Path, default=DEFAULT_STRONG)
    parser.add_argument("--peer", type=Path, default=DEFAULT_PEER)
    parser.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    parser.add_argument("--out-md", type=Path, default=DEFAULT_OUT_MD)
    args = parser.parse_args()

    data = combined_matrix(collect_pairs(args.strong), collect_pairs(args.peer))
    args.out_json.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_markdown(args.out_md, data)
    print(f"Wrote {args.out_json}")
    print(f"Wrote {args.out_md}")


if __name__ == "__main__":
    main()

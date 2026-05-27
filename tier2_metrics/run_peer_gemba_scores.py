#!/usr/bin/env python3
"""Run peer no-reference GEMBA scoring over the 3,000-item calibration sample.

This is a sensitivity analysis for the strong GEMBA panel. Candidate
translations are scored by peer models, excluding the model family that produced
the candidate translation:

- DeepSeek candidate: Qwen + Grok + Kimi
- Qwen candidate: DeepSeek + Grok + Kimi
- Grok candidate: DeepSeek + Qwen + Kimi

The script is resumable. Stop it at any time; rerunning skips completed scorer
calls in the same output file.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from run_gemba_scores import (  # noqa: E402
    DEFAULT_DELAY,
    DEFAULT_INPUT,
    DEFAULT_REASONING,
    ERROR_SENSITIVE_GEMBA_TEMPLATE,
    GEMBA_DA_NOREF_TEMPLATE,
    MAX_RETRIES,
    VALID_REASONING_LEVELS,
    build_prompt,
    call_openrouter,
    load_dotenv_upwards,
    max_tokens_for_model,
    read_json,
    relative_posix,
    write_json_atomic,
)


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = SCRIPT_DIR / "gemba" / "calibration_3000_peer_gemba_noref_scores.json"

PEER_SCORER_MODELS = {
    "deepseek": "deepseek/deepseek-v4-pro",
    "qwen": "qwen/qwen3.6-plus",
    "grok": "x-ai/grok-4.3",
    "kimi": "moonshotai/kimi-k2.6",
}

DEFAULT_PEER_MAP = {
    "deepseek": ["qwen", "grok", "kimi"],
    "qwen": ["deepseek", "grok", "kimi"],
    "grok": ["deepseek", "qwen", "kimi"],
}


def scorer_models_for_item(item: dict[str, Any], peer_map: dict[str, list[str]], model_ids: dict[str, str]) -> list[str]:
    candidate_model = item["candidate_model"].lower()
    if candidate_model not in peer_map:
        raise ValueError(f"Unsupported candidate model family: {item['candidate_model']!r}")
    return [model_ids[family] for family in peer_map[candidate_model]]


def expected_calls(output: dict[str, Any], peer_map: dict[str, list[str]], model_ids: dict[str, str]) -> int:
    return sum(len(scorer_models_for_item(item, peer_map, model_ids)) for item in output.get("items", []))


def completed_calls(output: dict[str, Any], peer_map: dict[str, list[str]], model_ids: dict[str, str]) -> int:
    done = 0
    for item in output.get("items", []):
        scores = item.get("gemba_scores") or {}
        for model in scorer_models_for_item(item, peer_map, model_ids):
            if model in scores:
                done += 1
    return done


def initialize_output(input_data: dict[str, Any], input_path: Path, output_path: Path, args: argparse.Namespace) -> dict[str, Any]:
    if output_path.exists():
        output = read_json(output_path)
        output.setdefault("metadata", {})
        output["metadata"]["last_resumed_at"] = datetime.now().isoformat()
        return output

    return {
        "metadata": {
            "created_at": datetime.now().isoformat(),
            "input_file": relative_posix(input_path),
            "prompt_mode": args.prompt_mode,
            "prompt_source": (
                "Kocmi and Federmann 2023 GEMBA-DA no-reference prompt, Appendix A.1, "
                "with an added numeric-only output constraint for chat-model reliability."
                if args.prompt_mode == "gemba"
                else "Alternative error-sensitive no-reference GEMBA-style prompt; not used in published results."
            ),
            "prompt_template": ERROR_SENSITIVE_GEMBA_TEMPLATE if args.prompt_mode == "error-sensitive" else GEMBA_DA_NOREF_TEMPLATE,
            "peer_scorer_models": PEER_SCORER_MODELS,
            "peer_map": DEFAULT_PEER_MAP,
            "self_scoring_policy": "Exclude the scorer family that produced the candidate translation.",
            "reasoning_effort": args.reasoning,
            "reasoning_policy": "Request none where supported; Gemini-style model special casing is inherited from the GEMBA helper, but this peer panel has no Gemini scorer by default. Reasoning output is excluded.",
            "temperature": args.temperature,
            "item_count": len(input_data["items"]),
        },
        "items": [
            {
                "calibration_id": item["calibration_id"],
                "passage_id": item["passage_id"],
                "candidate_model": item["model"],
                "risk_stratum": item["risk_stratum"],
                "novelty_band": item["novelty_band"],
                "peer_scorer_models": [PEER_SCORER_MODELS[family] for family in DEFAULT_PEER_MAP[item["model"].lower()]],
                "gemba_scores": {},
                "gemba_raw_answers": {},
                "gemba_usage": {},
                "gemba_response_ids": {},
                "gemba_scored_at": {},
            }
            for item in input_data["items"]
        ],
        "usage_by_model": {},
        "summary": {},
    }


def recompute_usage_and_summary(output: dict[str, Any], peer_map: dict[str, list[str]], model_ids: dict[str, str]) -> None:
    usage_totals: dict[str, dict[str, Any]] = {}
    complete_macro_scores = []
    scores_by_model = defaultdict(list)
    scores_by_candidate = defaultdict(list)
    complete_by_candidate = defaultdict(int)

    for item in output.get("items", []):
        scores = item.get("gemba_scores") or {}
        expected = scorer_models_for_item(item, peer_map, model_ids)
        for model, score in scores.items():
            scores_by_model[model].append(score)
        for model, usage in (item.get("gemba_usage") or {}).items():
            total = usage_totals.setdefault(
                model,
                {
                    "calls": 0,
                    "total_prompt_tokens": 0,
                    "total_completion_tokens": 0,
                    "total_reasoning_tokens": 0,
                    "total_tokens": 0,
                    "total_cost": 0.0,
                },
            )
            total["calls"] += 1
            total["total_prompt_tokens"] += usage.get("prompt_tokens", 0)
            total["total_completion_tokens"] += usage.get("completion_tokens", 0)
            total["total_reasoning_tokens"] += usage.get("reasoning_tokens", 0)
            total["total_tokens"] += usage.get("total_tokens", 0)
            total["total_cost"] += usage.get("cost", 0.0) or 0.0
        requested_scores = [scores[model] for model in expected if model in scores]
        if len(requested_scores) == len(expected):
            mean_score = sum(requested_scores) / len(requested_scores)
            complete_macro_scores.append(mean_score)
            scores_by_candidate[item["candidate_model"]].append(mean_score)
            complete_by_candidate[item["candidate_model"]] += 1

    def stats(values: list[float]) -> dict[str, Any]:
        if not values:
            return {"n": 0, "mean": None, "min": None, "max": None}
        return {"n": len(values), "mean": sum(values) / len(values), "min": min(values), "max": max(values)}

    output["usage_by_model"] = usage_totals
    output["summary"] = {
        "completed_scores": sum(len(item.get("gemba_scores") or {}) for item in output.get("items", [])),
        "expected_scores": expected_calls(output, peer_map, model_ids),
        "complete_macro_items": len(complete_macro_scores),
        "macro_score_stats": stats(complete_macro_scores),
        "score_stats_by_model": {model: stats(values) for model, values in sorted(scores_by_model.items())},
        "macro_score_stats_by_candidate_model": {model: stats(values) for model, values in sorted(scores_by_candidate.items())},
        "complete_items_by_candidate_model": dict(sorted(complete_by_candidate.items())),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run peer no-reference GEMBA scoring over calibration items.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--prompt-mode", choices=["gemba", "error-sensitive"], default="gemba")
    parser.add_argument("--reasoning", default=DEFAULT_REASONING, choices=VALID_REASONING_LEVELS)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=None, help="Override max_tokens for every scorer")
    parser.add_argument("--default-max-tokens", type=int, default=1024)
    parser.add_argument("--openai-max-tokens", type=int, default=768)
    parser.add_argument("--google-max-tokens", type=int, default=1024)
    parser.add_argument("--anthropic-max-tokens", type=int, default=2048)
    parser.add_argument("--delay", type=float, default=DEFAULT_DELAY)
    parser.add_argument("--timeout", type=int, default=240)
    parser.add_argument("--limit-calls", type=int, default=None, help="Stop after N new API calls")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    load_dotenv_upwards(PACKAGE_ROOT)
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key and not args.dry_run:
        raise SystemExit("OPENROUTER_API_KEY not found in environment or local/parent .env")

    input_data = read_json(args.input)
    input_items_by_id = {item["calibration_id"]: item for item in input_data["items"]}
    output = initialize_output(input_data, args.input, args.output, args)
    recompute_usage_and_summary(output, DEFAULT_PEER_MAP, PEER_SCORER_MODELS)

    total = expected_calls(output, DEFAULT_PEER_MAP, PEER_SCORER_MODELS)
    done = completed_calls(output, DEFAULT_PEER_MAP, PEER_SCORER_MODELS)
    print("=" * 72)
    print("Peer no-reference GEMBA scoring")
    print(f"Prompt mode: {args.prompt_mode}")
    print(f"Input: {args.input}")
    print(f"Output: {args.output}")
    print("Peer map:")
    for candidate, families in DEFAULT_PEER_MAP.items():
        print(f"  {candidate}: {', '.join(PEER_SCORER_MODELS[family] for family in families)}")
    print(f"Reasoning: {args.reasoning}")
    print(f"Completed requested calls: {done:,}/{total:,}")
    print("Loop order: item first, then missing peer scorers for that item.")
    print("Do not run multiple processes against the same output file.")
    print("=" * 72)

    if args.dry_run:
        for item in output["items"][:10]:
            expected = scorer_models_for_item(item, DEFAULT_PEER_MAP, PEER_SCORER_MODELS)
            missing = [model for model in expected if model not in (item.get("gemba_scores") or {})]
            print(item["calibration_id"], item["passage_id"], item["candidate_model"], "missing:", missing)
        return

    new_calls = 0
    for item_index, out_item in enumerate(output["items"], start=1):
        source_item = input_items_by_id[out_item["calibration_id"]]
        expected_scorers = scorer_models_for_item(out_item, DEFAULT_PEER_MAP, PEER_SCORER_MODELS)
        for scorer_model in expected_scorers:
            if scorer_model in (out_item.get("gemba_scores") or {}):
                continue
            print(
                f"[{item_index:04d}/{len(output['items'])}] {out_item['calibration_id']} "
                f"{out_item['passage_id']} candidate={out_item['candidate_model']} scorer={scorer_model} ... ",
                end="",
                flush=True,
            )
            prompt = build_prompt(source_item, args.prompt_mode)
            last_error: Exception | None = None
            for attempt in range(1, MAX_RETRIES + 1):
                try:
                    score, raw_answer, usage, response_id = call_openrouter(
                        api_key=api_key,
                        scorer_model=scorer_model,
                        prompt=prompt,
                        reasoning=args.reasoning,
                        temperature=args.temperature,
                        max_tokens=max_tokens_for_model(scorer_model, args),
                        timeout=args.timeout,
                    )
                    out_item.setdefault("gemba_scores", {})[scorer_model] = score
                    out_item.setdefault("gemba_raw_answers", {})[scorer_model] = raw_answer
                    out_item.setdefault("gemba_usage", {})[scorer_model] = usage
                    out_item.setdefault("gemba_response_ids", {})[scorer_model] = response_id
                    out_item.setdefault("gemba_scored_at", {})[scorer_model] = datetime.now().isoformat()
                    output["metadata"]["last_updated"] = datetime.now().isoformat()
                    recompute_usage_and_summary(output, DEFAULT_PEER_MAP, PEER_SCORER_MODELS)
                    write_json_atomic(args.output, output)
                    cost = f", cost=${usage['cost']:.6f}" if usage.get("cost") else ""
                    reasoning = f", reasoning={usage['reasoning_tokens']}" if usage.get("reasoning_tokens") else ""
                    print(f"{score} (tokens={usage['total_tokens']}{reasoning}{cost})")
                    new_calls += 1
                    break
                except Exception as exc:
                    last_error = exc
                    wait = min(60, 2**attempt)
                    print(f"\n  Error: {str(exc)[:500]}; retry {attempt}/{MAX_RETRIES} after {wait}s")
                    time.sleep(wait)
            else:
                print(f"\nStopping after {MAX_RETRIES} failed attempts: {last_error}")
                recompute_usage_and_summary(output, DEFAULT_PEER_MAP, PEER_SCORER_MODELS)
                write_json_atomic(args.output, output)
                sys.exit(1)

            if args.limit_calls is not None and new_calls >= args.limit_calls:
                print(f"Reached --limit-calls {args.limit_calls}; stopping.")
                recompute_usage_and_summary(output, DEFAULT_PEER_MAP, PEER_SCORER_MODELS)
                write_json_atomic(args.output, output)
                return
            if args.delay > 0:
                time.sleep(args.delay)

    recompute_usage_and_summary(output, DEFAULT_PEER_MAP, PEER_SCORER_MODELS)
    output["metadata"]["completed_at"] = datetime.now().isoformat()
    write_json_atomic(args.output, output)
    print("=" * 72)
    print("PEER GEMBA SCORING COMPLETE")
    for model, usage in output.get("usage_by_model", {}).items():
        print(
            f"{model}: calls={usage['calls']:,}, tokens={usage['total_tokens']:,}, "
            f"reasoning={usage['total_reasoning_tokens']:,}, cost=${usage['total_cost']:.6f}"
        )
    print(f"Output saved to {args.output}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Run no-reference GEMBA scoring over the 3,000-item calibration sample.

The script is resumable. It writes one combined output file containing every
calibration item and every completed scorer call. Stop it at any time; rerunning
skips completed scorer calls.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

try:
    import requests
except ImportError:
    print("Error: requests is not installed. Run: pip install requests")
    sys.exit(1)


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = PACKAGE_ROOT / "calibration_set" / "calibration_sample_3000.json"
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "gemba"
DEFAULT_OUTPUT = DEFAULT_OUTPUT_DIR / "calibration_3000_gemba_noref_scores.json"
OPENROUTER_API_URL = "https://openrouter.ai/api/v1/chat/completions"


def relative_posix(path: Path) -> str:
    """Return a posix-style path relative to the package root when possible."""
    try:
        return path.resolve().relative_to(PACKAGE_ROOT).as_posix()
    except ValueError:
        return path.as_posix()

DEFAULT_SCORER_MODELS = [
    "openai/gpt-5.5",
    "google/gemini-3.1-pro-preview",
    "anthropic/claude-sonnet-4.6",
]
VALID_REASONING_LEVELS = ["none", "minimal", "low", "medium", "high", "xhigh"]
DEFAULT_REASONING = "none"
DEFAULT_DELAY = 0.35
MAX_RETRIES = 5


GEMBA_DA_NOREF_TEMPLATE = """Score the following translation from {source_lang} to {target_lang} on a continuous scale from 0 to 100, where a score of zero means "no meaning preserved" and score of one hundred means "perfect meaning and grammar".

Return only a single integer from 0 to 100. Do not explain.

{source_lang} source: "{source_seg}"
{target_lang} translation: "{target_seg}"
Score: """


ERROR_SENSITIVE_GEMBA_TEMPLATE = """Score the following translation from {source_lang} to {target_lang} on a continuous scale from 0 to 100.

Assign a high score only if the translation is accurate, error-free, and grammatical.
Assign a lower score if the translation contains a translation error, even if the English is fluent or much of the meaning is preserved.
A score of zero means "no meaning preserved" and a score of one hundred means "perfect meaning, no translation errors, and perfect grammar".

Return only a single integer from 0 to 100. Do not explain.

{source_lang} source: "{source_seg}"
{target_lang} translation: "{target_seg}"
Score: """


def load_dotenv_upwards(start: Path) -> None:
    candidates = [start / ".env", *[parent / ".env" for parent in start.parents]]
    seen: set[Path] = set()
    for path in candidates:
        if path in seen or not path.exists():
            continue
        seen.add(path)
        for raw_line in path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip().strip("\"'")
            if key and key not in os.environ:
                os.environ[key] = value


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json_atomic(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def parse_models(raw: str) -> list[str]:
    if raw.strip().lower() in {"all", "default"}:
        return DEFAULT_SCORER_MODELS[:]
    models = [part.strip() for part in raw.split(",") if part.strip()]
    if not models:
        raise argparse.ArgumentTypeError("At least one model is required")
    return models


def sanitize_model_name(model: str) -> str:
    return re.sub(r'[/\\:*?"<>|]+', "-", model).strip("-")


def get_reasoning_config(model: str, effort: str) -> dict[str, Any]:
    if effort == "none" and model.lower().startswith("google/gemini"):
        return {"effort": "minimal", "exclude": True}
    return {"effort": effort, "exclude": True}


def max_tokens_for_model(model: str, args: argparse.Namespace) -> int:
    if args.max_tokens is not None:
        return args.max_tokens
    if model.startswith("anthropic/"):
        return args.anthropic_max_tokens
    if model.startswith("google/"):
        return args.google_max_tokens
    if model.startswith("openai/"):
        return args.openai_max_tokens
    return args.default_max_tokens


def normalize_usage(usage: dict[str, Any]) -> dict[str, Any]:
    completion_details = usage.get("completion_tokens_details") or {}
    reasoning_tokens = usage.get("reasoning_tokens", completion_details.get("reasoning_tokens", 0))
    raw_cost = (
        usage.get("cost")
        or usage.get("total_cost")
        or usage.get("estimated_cost")
        or usage.get("total_cost_usd")
        or 0
    )
    try:
        cost = float(raw_cost or 0)
    except (TypeError, ValueError):
        cost = 0.0
    return {
        "prompt_tokens": usage.get("prompt_tokens", 0) or 0,
        "completion_tokens": usage.get("completion_tokens", 0) or 0,
        "total_tokens": usage.get("total_tokens", 0) or 0,
        "reasoning_tokens": reasoning_tokens or 0,
        "cost": cost,
    }


def build_prompt(item: dict[str, Any], prompt_mode: str) -> str:
    template = ERROR_SENSITIVE_GEMBA_TEMPLATE if prompt_mode == "error-sensitive" else GEMBA_DA_NOREF_TEMPLATE
    return template.format(
        source_lang="Pali",
        target_lang="English",
        source_seg=item["pali"].replace('"', "'"),
        target_seg=item["candidate_translation"].replace('"', "'"),
    )


def parse_score(answer: str) -> int | None:
    text = answer.strip()
    text = re.sub(r"^```(?:text)?\s*\n?", "", text)
    text = re.sub(r"\n?\s*```$", "", text)
    patterns = [
        r"\bscore\s*[:=]\s*\**\s*([0-9]{1,3})\b",
        r"\*\*\s*([0-9]{1,3})\s*\*\*",
        r"^\s*([0-9]{1,3})\s*(?:/100)?\s*$",
        r"\b([0-9]{1,3})\s*/\s*100\b",
    ]
    for pattern in patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if match:
            score = int(match.group(1))
            if 0 <= score <= 100:
                return score

    numbers = [int(n) for n in re.findall(r"\b[0-9]{1,3}\b", text)]
    valid = [n for n in numbers if 0 <= n <= 100]
    if len(valid) == 1:
        return valid[0]
    return None


def call_openrouter(
    api_key: str,
    scorer_model: str,
    prompt: str,
    reasoning: str,
    temperature: float,
    max_tokens: int,
    timeout: int,
) -> tuple[int, str, dict[str, Any], str]:
    payload = {
        "model": scorer_model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
        "max_tokens": max_tokens,
        "reasoning": get_reasoning_config(scorer_model, reasoning),
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": os.environ.get("OPENROUTER_HTTP_REFERER", "https://gitlab.com/"),
        "X-Title": "Pali No-Reference GEMBA Calibration",
    }
    response = requests.post(OPENROUTER_API_URL, headers=headers, json=payload, timeout=timeout)
    try:
        response.raise_for_status()
    except requests.exceptions.HTTPError as exc:
        body = response.text[:1000] if response.text else ""
        raise RuntimeError(f"OpenRouter HTTP {response.status_code}: {body}") from exc

    data = response.json()
    choices = data.get("choices") or []
    if not choices:
        raise RuntimeError(f"No choices in response: {json.dumps(data)[:1000]}")
    content = choices[0].get("message", {}).get("content", "")
    if not content:
        raise RuntimeError(f"Empty response content: {json.dumps(choices[0])[:1000]}")
    score = parse_score(content)
    if score is None:
        raise ValueError(f"Could not parse GEMBA score from response: {content!r}")
    return score, content.strip(), normalize_usage(data.get("usage") or {}), data.get("id", "")


def output_path_for_mode(prompt_mode: str) -> Path:
    if prompt_mode == "error-sensitive":
        return DEFAULT_OUTPUT_DIR / "calibration_3000_gemba_error_sensitive_scores.json"
    return DEFAULT_OUTPUT


def initialize_output(input_data: dict[str, Any], input_path: Path, output_path: Path, models: list[str], args: argparse.Namespace) -> dict[str, Any]:
    if output_path.exists():
        output = read_json(output_path)
        output.setdefault("metadata", {})
        output["metadata"]["last_resumed_at"] = datetime.now().isoformat()
        known = output["metadata"].setdefault("scorer_models_requested", [])
        for model in models:
            if model not in known:
                known.append(model)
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
            "scorer_models_requested": models,
            "default_scorer_models": DEFAULT_SCORER_MODELS,
            "reasoning_effort": args.reasoning,
            "reasoning_policy": "Request none where supported; Gemini receives minimal because OpenRouter maps Gemini thinking levels differently. Reasoning output is excluded.",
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


def recompute_usage_and_summary(output: dict[str, Any], models: list[str]) -> None:
    usage_totals: dict[str, dict[str, Any]] = {}
    complete_macro_scores = []
    score_counts_by_model = defaultdict(list)
    for item in output.get("items", []):
        scores = item.get("gemba_scores") or {}
        for model, score in scores.items():
            score_counts_by_model[model].append(score)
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
        requested_scores = [scores[model] for model in models if model in scores]
        if len(requested_scores) == len(models):
            complete_macro_scores.append(sum(requested_scores) / len(requested_scores))

    def stats(values: list[float]) -> dict[str, Any]:
        if not values:
            return {"n": 0, "mean": None, "min": None, "max": None}
        return {
            "n": len(values),
            "mean": sum(values) / len(values),
            "min": min(values),
            "max": max(values),
        }

    output["usage_by_model"] = usage_totals
    output["summary"] = {
        "completed_scores": sum(len(item.get("gemba_scores") or {}) for item in output.get("items", [])),
        "expected_scores": len(output.get("items", [])) * len(models),
        "complete_macro_items": len(complete_macro_scores),
        "macro_score_stats": stats(complete_macro_scores),
        "score_stats_by_model": {model: stats(values) for model, values in sorted(score_counts_by_model.items())},
    }


def completed_calls(output: dict[str, Any], models: list[str]) -> int:
    return sum(1 for item in output.get("items", []) for model in models if model in (item.get("gemba_scores") or {}))


def main() -> None:
    parser = argparse.ArgumentParser(description="Run no-reference GEMBA scoring over calibration items.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--models", type=parse_models, default=DEFAULT_SCORER_MODELS, help="Comma-separated OpenRouter model IDs, or 'all'/'default'")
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

    models = args.models if isinstance(args.models, list) else DEFAULT_SCORER_MODELS
    output_path = args.output or output_path_for_mode(args.prompt_mode)
    load_dotenv_upwards(PACKAGE_ROOT)
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key and not args.dry_run:
        raise SystemExit("OPENROUTER_API_KEY not found in environment or local/parent .env")

    input_data = read_json(args.input)
    input_items_by_id = {item["calibration_id"]: item for item in input_data["items"]}
    output = initialize_output(input_data, args.input, output_path, models, args)
    recompute_usage_and_summary(output, models)

    total_calls = len(output["items"]) * len(models)
    done = completed_calls(output, models)
    print("=" * 72)
    print("No-reference GEMBA scoring")
    print(f"Prompt mode: {args.prompt_mode}")
    print(f"Input: {args.input}")
    print(f"Output: {output_path}")
    print(f"Models: {', '.join(models)}")
    print(f"Reasoning: {args.reasoning}")
    print(f"Completed requested calls: {done:,}/{total_calls:,}")
    print("Loop order: item first, then missing scorers for that item.")
    print("Do not run multiple processes against the same output file.")
    print("=" * 72)

    if args.dry_run:
        for item in output["items"][:5]:
            missing = [model for model in models if model not in (item.get("gemba_scores") or {})]
            print(item["calibration_id"], item["passage_id"], item["candidate_model"], "missing:", missing)
        return

    new_calls = 0
    for item_index, out_item in enumerate(output["items"], start=1):
        source_item = input_items_by_id[out_item["calibration_id"]]
        for scorer_model in models:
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
                    recompute_usage_and_summary(output, models)
                    write_json_atomic(output_path, output)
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
                recompute_usage_and_summary(output, models)
                write_json_atomic(output_path, output)
                sys.exit(1)

            if args.limit_calls is not None and new_calls >= args.limit_calls:
                print(f"Reached --limit-calls {args.limit_calls}; stopping.")
                recompute_usage_and_summary(output, models)
                write_json_atomic(output_path, output)
                return
            if args.delay > 0:
                time.sleep(args.delay)

    recompute_usage_and_summary(output, models)
    output["metadata"]["completed_at"] = datetime.now().isoformat()
    write_json_atomic(output_path, output)
    print("=" * 72)
    print("GEMBA SCORING COMPLETE")
    for model, usage in output.get("usage_by_model", {}).items():
        print(
            f"{model}: calls={usage['calls']:,}, tokens={usage['total_tokens']:,}, "
            f"reasoning={usage['total_reasoning_tokens']:,}, cost=${usage['total_cost']:.6f}"
        )
    print(f"Output saved to {output_path}")


if __name__ == "__main__":
    main()

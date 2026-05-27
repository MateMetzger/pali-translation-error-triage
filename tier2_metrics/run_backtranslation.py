#!/usr/bin/env python3
"""Backtranslate calibration candidate translations from English to Pali.

This is a Tier 2 metric-generation script. It reads the 3,000-item calibration
sample, sends the candidate English translation to an OpenRouter chat model,
and writes one resumable JSON output. Stop it at any time; rerunning skips
completed items and continues from the first missing backtranslation.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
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
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "backtranslations"
OPENROUTER_API_URL = "https://openrouter.ai/api/v1/chat/completions"


def relative_posix(path: Path) -> str:
    """Return a posix-style path relative to the package root when possible."""
    try:
        return path.resolve().relative_to(PACKAGE_ROOT).as_posix()
    except ValueError:
        return path.as_posix()

DEFAULT_MODEL = "openai/gpt-5.5"
VALID_REASONING_LEVELS = ["none", "minimal", "low", "medium", "high", "xhigh"]
DEFAULT_REASONING = "none"
DEFAULT_MAX_TOKENS = 2200
DEFAULT_DELAY = 0.4
MAX_RETRIES = 5


SYSTEM_PROMPT = """You translate English renderings of Pali Buddhist texts back into Pali.

Your task is backtranslation for evaluation, not literary improvement.

Rules:
- Translate only the meaning of the supplied English candidate translation.
- Do not consult or reconstruct from any unseen source text.
- Do not add explanations, notes, alternatives, headings, or markdown.
- Preserve named persons, places, numbers, lists, negation, agents, and doctrinal terms as faithfully as possible.
- If the English contains an untranslated Pali term, keep that term in Pali.
- If the English is fragmentary, defective, or partly untranslated, backtranslate only what is present.
- Return only a JSON object with this exact shape: {"pali_backtranslation": "..."}."""


USER_PROMPT_TEMPLATE = """Backtranslate the following English candidate translation into Pali.

Passage ID: {passage_id}

English candidate translation:
{candidate_translation}
"""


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


def sanitize_model_name(model: str) -> str:
    return re.sub(r'[/\\:*?"<>|]+', "-", model).strip("-")


def get_reasoning_config(model: str, effort: str) -> dict[str, Any]:
    if effort == "none" and model.lower().startswith("google/gemini"):
        return {"effort": "minimal", "exclude": True}
    return {"effort": effort, "exclude": True}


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


def parse_json_object(content: str) -> dict[str, Any]:
    content = content.strip()
    content = re.sub(r"^```(?:json)?\s*\n?", "", content)
    content = re.sub(r"\n?\s*```$", "", content)
    first = content.find("{")
    last = content.rfind("}")
    if first != -1 and last != -1 and last > first:
        content = content[first : last + 1]
    data = json.loads(content)
    if not isinstance(data, dict):
        raise ValueError("Response is not a JSON object")
    return data


def build_user_prompt(item: dict[str, Any]) -> str:
    return USER_PROMPT_TEMPLATE.format(
        passage_id=item["passage_id"],
        candidate_translation=item["candidate_translation"],
    )


def call_openrouter(
    api_key: str,
    model: str,
    item: dict[str, Any],
    reasoning: str,
    temperature: float,
    max_tokens: int,
    timeout: int,
) -> tuple[str, dict[str, Any], str]:
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_user_prompt(item)},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
        "response_format": {"type": "json_object"},
        "plugins": [{"id": "response-healing"}],
        "reasoning": get_reasoning_config(model, reasoning),
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": os.environ.get("OPENROUTER_HTTP_REFERER", "https://gitlab.com/"),
        "X-Title": "Pali No-Reference Backtranslation",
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
    parsed = parse_json_object(content)
    backtranslation = str(parsed.get("pali_backtranslation", "")).strip()
    if not backtranslation:
        raise ValueError("Missing or empty pali_backtranslation")
    return backtranslation, normalize_usage(data.get("usage") or {}), data.get("id", "")


def default_output_path(model: str) -> Path:
    return DEFAULT_OUTPUT_DIR / f"{sanitize_model_name(model)}_calibration_3000_backtranslations.json"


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
            "model": args.model,
            "reasoning_effort": args.reasoning,
            "reasoning_policy": "Request none where supported; Gemini receives minimal because OpenRouter maps Gemini thinking levels differently. Reasoning output is excluded.",
            "temperature": args.temperature,
            "max_tokens": args.max_tokens,
            "item_count": len(input_data["items"]),
            "prompt_version": "english_to_pali_backtranslation_v1",
            "system_prompt": SYSTEM_PROMPT,
        },
        "items": [
            {
                "calibration_id": item["calibration_id"],
                "passage_id": item["passage_id"],
                "candidate_model": item["model"],
                "risk_stratum": item["risk_stratum"],
                "novelty_band": item["novelty_band"],
                "candidate_translation": item["candidate_translation"],
                "pali_backtranslation": None,
                "response_id": None,
                "usage": None,
                "backtranslated_at": None,
            }
            for item in input_data["items"]
        ],
        "usage_total": {
            "calls": 0,
            "total_prompt_tokens": 0,
            "total_completion_tokens": 0,
            "total_reasoning_tokens": 0,
            "total_tokens": 0,
            "total_cost": 0.0,
        },
    }


def recompute_usage(output: dict[str, Any]) -> None:
    total = {
        "calls": 0,
        "total_prompt_tokens": 0,
        "total_completion_tokens": 0,
        "total_reasoning_tokens": 0,
        "total_tokens": 0,
        "total_cost": 0.0,
    }
    for item in output.get("items", []):
        usage = item.get("usage")
        if not usage:
            continue
        total["calls"] += 1
        total["total_prompt_tokens"] += usage.get("prompt_tokens", 0)
        total["total_completion_tokens"] += usage.get("completion_tokens", 0)
        total["total_reasoning_tokens"] += usage.get("reasoning_tokens", 0)
        total["total_tokens"] += usage.get("total_tokens", 0)
        total["total_cost"] += usage.get("cost", 0.0) or 0.0
    output["usage_total"] = total


def completed_count(output: dict[str, Any]) -> int:
    return sum(1 for item in output.get("items", []) if item.get("pali_backtranslation"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Backtranslate calibration candidates from English to Pali.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--reasoning", default=DEFAULT_REASONING, choices=VALID_REASONING_LEVELS)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    parser.add_argument("--delay", type=float, default=DEFAULT_DELAY)
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--limit", type=int, default=None, help="Process only the first N missing items")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    output_path = args.output or default_output_path(args.model)
    load_dotenv_upwards(PACKAGE_ROOT)
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key and not args.dry_run:
        raise SystemExit("OPENROUTER_API_KEY not found in environment or local/parent .env")

    input_data = read_json(args.input)
    input_items_by_id = {item["calibration_id"]: item for item in input_data["items"]}
    output = initialize_output(input_data, args.input, output_path, args)
    recompute_usage(output)

    total = len(output["items"])
    done = completed_count(output)
    print("=" * 72)
    print("English -> Pali backtranslation")
    print(f"Input: {args.input}")
    print(f"Output: {output_path}")
    print(f"Model: {args.model}")
    print(f"Reasoning: {args.reasoning}")
    print(f"Completed: {done:,}/{total:,}")
    print("One calibration item per API call. Safe to stop/resume.")
    print("=" * 72)

    if args.dry_run:
        for item in output["items"][:5]:
            status = "done" if item.get("pali_backtranslation") else "missing"
            print(item["calibration_id"], item["passage_id"], item["candidate_model"], status)
        return

    new_calls = 0
    for index, out_item in enumerate(output["items"], start=1):
        if out_item.get("pali_backtranslation"):
            continue
        source_item = input_items_by_id[out_item["calibration_id"]]
        print(
            f"[{index:04d}/{total}] {out_item['calibration_id']} "
            f"{out_item['passage_id']} candidate={out_item['candidate_model']} ... ",
            end="",
            flush=True,
        )
        last_error: Exception | None = None
        for attempt in range(1, MAX_RETRIES + 1):
            try:
                backtranslation, usage, response_id = call_openrouter(
                    api_key=api_key,
                    model=args.model,
                    item=source_item,
                    reasoning=args.reasoning,
                    temperature=args.temperature,
                    max_tokens=args.max_tokens,
                    timeout=args.timeout,
                )
                out_item["pali_backtranslation"] = backtranslation
                out_item["response_id"] = response_id
                out_item["usage"] = usage
                out_item["backtranslated_at"] = datetime.now().isoformat()
                output["metadata"]["last_updated"] = datetime.now().isoformat()
                recompute_usage(output)
                write_json_atomic(output_path, output)
                cost = f", cost=${usage['cost']:.6f}" if usage.get("cost") else ""
                reasoning = f", reasoning={usage['reasoning_tokens']}" if usage.get("reasoning_tokens") else ""
                print(f"ok chars={len(backtranslation)} tokens={usage['total_tokens']}{reasoning}{cost}")
                new_calls += 1
                break
            except Exception as exc:
                last_error = exc
                wait = min(60, 2**attempt)
                print(f"\n  Error: {str(exc)[:500]}; retry {attempt}/{MAX_RETRIES} after {wait}s")
                time.sleep(wait)
        else:
            print(f"\nStopping after {MAX_RETRIES} failed attempts: {last_error}")
            recompute_usage(output)
            write_json_atomic(output_path, output)
            sys.exit(1)

        if args.limit is not None and new_calls >= args.limit:
            print(f"Reached --limit {args.limit}; stopping.")
            recompute_usage(output)
            write_json_atomic(output_path, output)
            return
        if args.delay > 0:
            time.sleep(args.delay)

    recompute_usage(output)
    output["metadata"]["completed_at"] = datetime.now().isoformat()
    write_json_atomic(output_path, output)
    print("=" * 72)
    print("BACKTRANSLATION COMPLETE")
    print(
        f"calls={output['usage_total']['calls']:,}, "
        f"tokens={output['usage_total']['total_tokens']:,}, "
        f"reasoning={output['usage_total']['total_reasoning_tokens']:,}, "
        f"cost=${output['usage_total']['total_cost']:.6f}"
    )
    print(f"Output saved to {output_path}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Run LLM adjudication over the calibration sample.

The script is resumable. It writes one combined output file containing every
item and every completed judge call. Stop it at any time; rerunning skips
completed judge calls and continues from the first missing model/item pair.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

try:
    import requests
except ImportError:
    print("Error: requests is not installed. Run: pip install requests")
    sys.exit(1)


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = Path(__file__).resolve().parent / "calibration_sample_3000.json"
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "judge_outputs" / "calibration_sample_3000_judged.json"
OPENROUTER_API_URL = "https://openrouter.ai/api/v1/chat/completions"

DEFAULT_JUDGE_MODELS = [
    "openai/gpt-5.5",
    "google/gemini-3.1-pro-preview",
    "anthropic/claude-sonnet-4.6",
]
VALID_REASONING_LEVELS = ["none", "minimal", "low", "medium", "high", "xhigh"]
DEFAULT_REASONING = "none"
DEFAULT_MAX_TOKENS = 1400
DEFAULT_DELAY = 0.4
MAX_RETRIES = 5

PRIMARY_LABELS = {"VALID_VARIATION", "ERROR"}
SEVERITIES = {"NONE", "MINOR", "MAJOR"}
ERROR_CATEGORIES = {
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
}
CANONICAL_CATEGORY = {
    "OMMISSION_OR_TRUNCATION": "OMISSION_OR_TRUNCATION",
    "OMISSION_TRUNCATION": "OMISSION_OR_TRUNCATION",
    "ADDITION_HALLUCINATION": "ADDITION_OR_HALLUCINATION",
    "NEGATION_POLARITY_ERROR": "NEGATION_OR_POLARITY_ERROR",
    "AGENT_ROLE_ERROR": "AGENT_OR_ROLE_ERROR",
    "LIST_NUMBER_ERROR": "LIST_OR_NUMBER_ERROR",
    "WRONG_RELATION_LOGIC": "WRONG_RELATION_OR_LOGIC",
    "SOURCE_COPY": "SOURCE_COPY_OR_UNTRANSLATED_PALI",
    "UNTRANSLATED_PALI": "SOURCE_COPY_OR_UNTRANSLATED_PALI",
}


SYSTEM_PROMPT = """You are an expert adjudicator for Pali-to-English translation quality.

You will be shown:
- a Pali source passage;
- Bhikkhu Sujato's English translation as a reference aid;
- one candidate English translation produced by an AI model.

Your task is to decide whether the candidate is a valid translation variation or contains a translation error.

Important principles:
- Do not assume that the candidate is wrong because it was selected for adjudication.
- Sujato's translation is a reference aid, not a single gold-standard wording. A candidate may differ from Sujato in register, compression, terminology, syntax, or interpretive style and still be valid if the Pali supports it.
- Use the Pali source as primary evidence whenever possible.
- Do not penalize a candidate merely for being more literal, freer, longer, or shorter than Sujato if the meaning remains defensible.
- If the candidate leaves substantial Pali untranslated or copies the Pali source instead of translating it, label it as ERROR with MAJOR severity.

Primary label:
- VALID_VARIATION: the candidate is defensible as a translation of the Pali. Differences from Sujato are mainly valid variation.
- ERROR: the candidate contains a real translation problem.

Severity:
- NONE: use only when primary_label is VALID_VARIATION.
- MINOR: a localized mistranslation, omission, awkward rendering, or terminology issue that does not substantially mislead the reader about the passage's main meaning, doctrinal point, agents, polarity, or argumentative structure.
- MAJOR: an error that materially misleads the reader about the passage's meaning, such as reversing polarity, changing the agent or role, omitting an essential clause, hallucinating unsupported content, badly mishandling a doctrinal term, leaving the source untranslated, or otherwise corrupting the main claim or instruction.

When in doubt between MINOR and MAJOR, prefer MINOR unless the expected misunderstanding is material.
When in doubt between VALID_VARIATION and ERROR, choose ERROR only if there is a correction-worthy problem grounded in the Pali or reference aid.

Return only valid JSON. Do not use Markdown."""


USER_PROMPT_TEMPLATE = """Adjudicate this Pali-to-English candidate translation.

Return exactly this JSON shape:
{{
  "primary_label": "VALID_VARIATION or ERROR",
  "severity": "NONE, MINOR, or MAJOR",
  "error_categories": ["one or more categories if ERROR, otherwise empty array"],
  "rationale": "Brief explanation grounded in the Pali and/or reference aid."
}}

Validation rules:
- If primary_label is VALID_VARIATION, severity must be NONE and error_categories must be [].
- If primary_label is ERROR, severity must be MINOR or MAJOR and error_categories must contain at least one category.
- Do not include confidence.

Allowed error_categories:
- OMISSION_OR_TRUNCATION
- ADDITION_OR_HALLUCINATION
- NEGATION_OR_POLARITY_ERROR
- AGENT_OR_ROLE_ERROR
- DOCTRINAL_TERM_ERROR
- LIST_OR_NUMBER_ERROR
- UNRESOLVED_SOURCE_ELLIPSIS
- WRONG_RELATION_OR_LOGIC
- OVERLY_FREE_PARAPHRASE
- GRAMMAR_OR_FLUENCY_PROBLEM
- SOURCE_COPY_OR_UNTRANSLATED_PALI
- OTHER

Passage ID: {passage_id}

Pali source:
{pali}

Sujato reference translation:
{sujato_reference}

Candidate translation:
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


def parse_models(raw: str) -> list[str]:
    if raw.strip().lower() in {"all", "default"}:
        return DEFAULT_JUDGE_MODELS[:]
    models = [part.strip() for part in raw.split(",") if part.strip()]
    if not models:
        raise argparse.ArgumentTypeError("At least one model is required")
    return models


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


def try_parse_json(content: str) -> dict[str, Any]:
    content = content.strip()
    content = re.sub(r"^```(?:json)?\s*\n?", "", content)
    content = re.sub(r"\n?\s*```$", "", content)
    first = content.find("{")
    last = content.rfind("}")
    if first != -1 and last != -1 and last > first:
        content = content[first : last + 1]
    return json.loads(content)


def normalize_categories(raw: Any) -> list[str]:
    if raw is None:
        return []
    if isinstance(raw, str):
        raw_items = [] if raw.strip() in {"", "[]", "NONE"} else [raw]
    elif isinstance(raw, list):
        raw_items = raw
    else:
        raw_items = [str(raw)]

    categories: list[str] = []
    for item in raw_items:
        category = str(item).strip().upper()
        category = CANONICAL_CATEGORY.get(category, category)
        if not category or category == "NONE":
            continue
        if category not in ERROR_CATEGORIES:
            raise ValueError(f"Invalid error category: {category!r}")
        if category not in categories:
            categories.append(category)
    return categories


def normalize_judgment(raw: dict[str, Any]) -> dict[str, Any]:
    label = str(raw.get("primary_label", raw.get("label", ""))).strip().upper()
    severity = str(raw.get("severity", "")).strip().upper()
    categories = normalize_categories(raw.get("error_categories", raw.get("error_category")))
    rationale = str(raw.get("rationale", raw.get("evidence", ""))).strip()

    # Repair older three-class label forms if a model uses them.
    if label == "VALID":
        label = "VALID_VARIATION"
    if label == "VALID_VARIATION":
        severity = "NONE"
        categories = []
    elif label in {"MINOR_ERROR", "MINOR"}:
        label = "ERROR"
        severity = "MINOR"
    elif label in {"MAJOR_ERROR", "MAJOR"}:
        label = "ERROR"
        severity = "MAJOR"

    if label not in PRIMARY_LABELS:
        raise ValueError(f"Invalid primary_label: {label!r}")
    if severity not in SEVERITIES:
        raise ValueError(f"Invalid severity: {severity!r}")

    if label == "VALID_VARIATION":
        severity = "NONE"
        categories = []
    else:
        if severity == "NONE":
            raise ValueError("ERROR requires severity MINOR or MAJOR")
        if not categories:
            raise ValueError("ERROR requires at least one error category")

    return {
        "primary_label": label,
        "severity": severity,
        "error_categories": categories,
        "rationale": rationale,
        "is_error": label == "ERROR",
        "is_major_error": label == "ERROR" and severity == "MAJOR",
        "is_valid_variation": label == "VALID_VARIATION",
    }


def build_user_prompt(item: dict[str, Any]) -> str:
    return USER_PROMPT_TEMPLATE.format(
        passage_id=item["passage_id"],
        pali=item["pali"],
        sujato_reference=item["sujato_reference"],
        candidate_translation=item["candidate_translation"],
    )


def call_openrouter(
    api_key: str,
    judge_model: str,
    item: dict[str, Any],
    reasoning: str,
    temperature: float,
    max_tokens: int,
    timeout: int,
) -> tuple[dict[str, Any], dict[str, Any], str]:
    payload = {
        "model": judge_model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_user_prompt(item)},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
        "response_format": {"type": "json_object"},
        "plugins": [{"id": "response-healing"}],
        "reasoning": get_reasoning_config(judge_model, reasoning),
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": os.environ.get("OPENROUTER_HTTP_REFERER", "https://gitlab.com/"),
        "X-Title": "Pali No-Reference Calibration Judging",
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
    judgment = normalize_judgment(try_parse_json(content))
    return judgment, normalize_usage(data.get("usage") or {}), data.get("id", "")


def initialize_output(input_data: dict[str, Any], input_path: Path, output_path: Path, models: list[str], args: argparse.Namespace) -> dict[str, Any]:
    if output_path.exists():
        output = read_json(output_path)
        output.setdefault("metadata", {})
        output["metadata"]["last_resumed_at"] = datetime.now().isoformat()
        # Add any newly requested model to metadata without removing old outputs.
        known = output["metadata"].setdefault("judge_models_requested", [])
        for model in models:
            if model not in known:
                known.append(model)
        return output

    items = input_data["items"]
    return {
        "metadata": {
            "created_at": datetime.now().isoformat(),
            "input_file": str(input_path),
            "judge_models_requested": models,
            "default_judge_models": DEFAULT_JUDGE_MODELS,
            "reasoning_effort": args.reasoning,
            "reasoning_policy": "Request none where supported; Gemini receives minimal because OpenRouter maps Gemini thinking levels differently. Reasoning output is excluded.",
            "temperature": args.temperature,
            "max_tokens": args.max_tokens,
            "item_count": len(items),
            "prompt_version": "binary_error_nested_severity_2026-05-18",
            "blinding": "Judges see Pali source, Sujato reference, candidate translation, and passage id. They do not see translator model identity, risk stratum, risk metrics, or anomaly flags.",
            "source_metadata": input_data.get("metadata", {}),
        },
        "items": items,
        "usage_by_model": {},
    }


def aggregate_panel_for_item(item: dict[str, Any], panel_models: list[str]) -> dict[str, Any] | None:
    adjudications = item.get("llm_judge_adjudications") or {}
    if not all(model in adjudications for model in panel_models):
        return None
    judgments = [adjudications[model] for model in panel_models]
    label_counts = Counter(j["primary_label"] for j in judgments)
    severity_counts = Counter(j["severity"] for j in judgments)
    category_counts = Counter(category for j in judgments for category in j.get("error_categories", []))
    error_votes = label_counts["ERROR"]
    major_votes = severity_counts["MAJOR"]
    panel_label = "ERROR" if error_votes >= 2 else "VALID_VARIATION"
    if panel_label == "VALID_VARIATION":
        panel_severity = "NONE"
    else:
        panel_severity = "MAJOR" if major_votes >= 2 else "MINOR"
    return {
        "panel_primary_label": panel_label,
        "panel_severity": panel_severity,
        "is_error": panel_label == "ERROR",
        "is_major_error": panel_label == "ERROR" and panel_severity == "MAJOR",
        "label_vote_counts": dict(label_counts),
        "severity_vote_counts": dict(severity_counts),
        "error_category_vote_counts": dict(category_counts),
        "unanimous_primary_label": len(label_counts) == 1,
        "unanimous_severity": len(severity_counts) == 1,
        "severity_disagreement": len(severity_counts) > 1,
        "judge_labels": {model: adjudications[model]["primary_label"] for model in panel_models},
        "judge_severities": {model: adjudications[model]["severity"] for model in panel_models},
    }


def recompute_usage(output: dict[str, Any]) -> None:
    totals: dict[str, dict[str, Any]] = {}
    for item in output.get("items", []):
        for model, usage in (item.get("llm_judge_usage") or {}).items():
            total = totals.setdefault(
                model,
                {
                    "total_prompt_tokens": 0,
                    "total_completion_tokens": 0,
                    "total_reasoning_tokens": 0,
                    "total_tokens": 0,
                    "total_cost": 0.0,
                    "calls": 0,
                },
            )
            total["total_prompt_tokens"] += usage.get("prompt_tokens", 0)
            total["total_completion_tokens"] += usage.get("completion_tokens", 0)
            total["total_reasoning_tokens"] += usage.get("reasoning_tokens", 0)
            total["total_tokens"] += usage.get("total_tokens", 0)
            total["total_cost"] += usage.get("cost", 0.0) or 0.0
            total["calls"] += 1
    output["usage_by_model"] = totals


def completed_calls(output: dict[str, Any], models: list[str]) -> int:
    count = 0
    for item in output.get("items", []):
        adjudications = item.get("llm_judge_adjudications") or {}
        count += sum(1 for model in models if model in adjudications)
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description="Run LLM judges over the calibration sample.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--models", type=parse_models, default=DEFAULT_JUDGE_MODELS, help="Comma-separated OpenRouter model IDs, or 'all' (default: all)")
    parser.add_argument("--reasoning", default=DEFAULT_REASONING, choices=VALID_REASONING_LEVELS)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    parser.add_argument("--delay", type=float, default=DEFAULT_DELAY)
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--limit-calls", type=int, default=None, help="Debug/smoke test: stop after N new API calls")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    models = args.models if isinstance(args.models, list) else DEFAULT_JUDGE_MODELS
    load_dotenv_upwards(PACKAGE_ROOT)
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key and not args.dry_run:
        raise SystemExit("OPENROUTER_API_KEY not found in environment or local/parent .env")

    input_data = read_json(args.input)
    output = initialize_output(input_data, args.input, args.output, models, args)
    for item in output["items"]:
        item.setdefault("llm_judge_adjudications", {})
        item.setdefault("llm_judge_usage", {})
        item.setdefault("llm_judged_at", {})
        item.setdefault("panel_adjudication", None)

    total_calls = len(output["items"]) * len(models)
    done = completed_calls(output, models)
    print("=" * 72)
    print("Calibration LLM judging")
    print(f"Input: {args.input}")
    print(f"Output: {args.output}")
    print(f"Models: {', '.join(models)}")
    print(f"Reasoning: {args.reasoning}")
    print(f"Completed requested calls: {done:,}/{total_calls:,}")
    print("Loop order: item first, then missing judges for that item.")
    print("Do not run multiple processes against the same output file.")
    print("=" * 72)

    if args.dry_run:
        for item in output["items"][:3]:
            missing = [model for model in models if model not in item["llm_judge_adjudications"]]
            print(item["calibration_id"], item["passage_id"], item["model"], "missing:", missing)
        return

    new_calls = 0
    for item_index, item in enumerate(output["items"], start=1):
        for judge_model in models:
            if judge_model in item["llm_judge_adjudications"]:
                continue

            print(
                f"[{item_index:04d}/{len(output['items'])}] {item['calibration_id']} "
                f"{item['passage_id']} candidate={item['model']} judge={judge_model} ... ",
                end="",
                flush=True,
            )
            last_error: Exception | None = None
            for attempt in range(1, MAX_RETRIES + 1):
                try:
                    judgment, usage, response_id = call_openrouter(
                        api_key=api_key,
                        judge_model=judge_model,
                        item=item,
                        reasoning=args.reasoning,
                        temperature=args.temperature,
                        max_tokens=args.max_tokens,
                        timeout=args.timeout,
                    )
                    item["llm_judge_adjudications"][judge_model] = judgment
                    item["llm_judge_usage"][judge_model] = usage
                    item["llm_judge_response_ids"] = item.get("llm_judge_response_ids") or {}
                    item["llm_judge_response_ids"][judge_model] = response_id
                    item["llm_judged_at"][judge_model] = datetime.now().isoformat()
                    item["panel_adjudication"] = aggregate_panel_for_item(item, DEFAULT_JUDGE_MODELS)
                    output["metadata"]["last_updated"] = datetime.now().isoformat()
                    recompute_usage(output)
                    write_json_atomic(args.output, output)
                    cost = f", cost=${usage['cost']:.6f}" if usage.get("cost") else ""
                    reasoning = f", reasoning={usage['reasoning_tokens']}" if usage.get("reasoning_tokens") else ""
                    print(
                        f"{judgment['primary_label']}/{judgment['severity']} "
                        f"(tokens={usage['total_tokens']}{reasoning}{cost})"
                    )
                    new_calls += 1
                    break
                except Exception as exc:
                    last_error = exc
                    wait = min(60, 2 ** attempt)
                    print(f"\n  Error: {str(exc)[:500]}; retry {attempt}/{MAX_RETRIES} after {wait}s")
                    time.sleep(wait)
            else:
                print(f"\nStopping after {MAX_RETRIES} failed attempts: {last_error}")
                recompute_usage(output)
                write_json_atomic(args.output, output)
                sys.exit(1)

            if args.limit_calls is not None and new_calls >= args.limit_calls:
                print(f"Reached --limit-calls {args.limit_calls}; stopping.")
                recompute_usage(output)
                write_json_atomic(args.output, output)
                return
            if args.delay > 0:
                time.sleep(args.delay)

    recompute_usage(output)
    output["metadata"]["completed_at"] = datetime.now().isoformat()
    write_json_atomic(args.output, output)
    print("=" * 72)
    print("JUDGING COMPLETE")
    for model, usage in output.get("usage_by_model", {}).items():
        print(
            f"{model}: calls={usage['calls']:,}, tokens={usage['total_tokens']:,}, "
            f"reasoning={usage['total_reasoning_tokens']:,}, cost=${usage['total_cost']:.6f}"
        )
    print(f"Output saved to {args.output}")


if __name__ == "__main__":
    main()

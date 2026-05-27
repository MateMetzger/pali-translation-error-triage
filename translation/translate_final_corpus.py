#!/usr/bin/env python3
"""Translate the final Sujato-aligned Pali test corpus through OpenRouter.

It reads the local final corpus file, sends only Pali passages to the model,
and writes resumable translation files under translation/outputs by default.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from datetime import datetime
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

try:
    import requests
except ImportError:
    print("Error: requests is not installed. Run: pip install requests")
    sys.exit(1)

try:
    import tiktoken
except ImportError:
    print("Error: tiktoken is not installed. Run: pip install tiktoken")
    sys.exit(1)


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = PACKAGE_ROOT / "corpus_sampling" / "final_sujato_test_corpus.json"
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
OPENROUTER_API_URL = "https://openrouter.ai/api/v1/chat/completions"

VALID_REASONING_LEVELS = ["none", "minimal", "low", "medium", "high", "xhigh"]
DEFAULT_BATCH_TOKENS = 3000
DEFAULT_MAX_TOKENS = 10000
DEFAULT_DELAY = 0.5
MAX_RETRIES = 5
PALI_DIACRITICS = set("āīūḍḷṃṁṅñṇṭ")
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
}

SYSTEM_PROMPT = """Translate the following Pali passages into English.
Return a JSON object with the same keys and the English translations as values.
Do not add text that is not present in the input.

IMPORTANT: For valid JSON, never use double quotes inside translation values.
- Use single quotes for dialogue: 'Hello,' he said.
- Use backticks for nested quotes: 'He said `hello` to me.'

Example:
Input: {"mn1:5": "Pathavī pathavīti sañjānāti.", "mn1:6": "Āpo āpoti sañjānāti."}
Output: {"mn1:5": "They perceive earth as earth.", "mn1:6": "They perceive water as water."}

Output ONLY the JSON object, no other text."""


def load_local_dotenv(path: Path) -> None:
    """Load KEY=VALUE lines from the test-local .env without touching parent dirs."""
    if not path.exists():
        return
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


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{path.name}.tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        f.write(json.dumps(data, ensure_ascii=False, indent=2))
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, path)


def load_existing_output(path: Path) -> dict[str, Any]:
    """Load a resumable output file, tolerating empty/corrupt stale files."""
    if not path.exists():
        return {}
    if path.stat().st_size == 0:
        print(f"Warning: existing output file is empty; starting a fresh output file: {path}")
        return {}
    try:
        data = read_json(path)
    except json.JSONDecodeError as exc:
        timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        corrupt_path = path.with_name(f"{path.name}.corrupt-{timestamp}")
        path.replace(corrupt_path)
        print(f"Warning: existing output JSON was corrupt and was moved to: {corrupt_path}")
        print(f"JSON error: {exc}")
        print("Starting a fresh output file.")
        return {}
    if not isinstance(data, dict):
        raise RuntimeError(f"Existing output is not a JSON object: {path}")
    return data


def sanitize_model_name(model: str) -> str:
    return re.sub(r'[/\\:*?"<>|]', "-", model)


def get_reasoning_config(model: str, effort: str) -> dict[str, Any]:
    """Return OpenRouter reasoning config with reasoning text excluded.

    OpenRouter supports reasoning.effort="none" for many models. Gemini models
    are mapped to Google's thinking levels, where "minimal" is the closest
    portable request when "none" is not available.
    """
    if effort == "none" and model.lower().startswith("google/gemini"):
        return {"effort": "minimal", "exclude": True}
    return {"effort": effort, "exclude": True}


def tokenizer() -> Any:
    return tiktoken.get_encoding("cl100k_base")


def count_tokens(text: str, enc: Any) -> int:
    return len(enc.encode(text))


def load_passages(input_path: Path, only_band: str | None, limit: int | None) -> dict[str, dict[str, Any]]:
    data = read_json(input_path)
    if "passages" not in data or not isinstance(data["passages"], list):
        raise ValueError(f"Expected {input_path} to contain a top-level 'passages' list")

    passages: dict[str, dict[str, Any]] = {}
    for item in data["passages"]:
        if only_band and item.get("novelty_band") != only_band:
            continue
        pid = item.get("passage_id")
        pali = item.get("pali")
        if not pid or not isinstance(pali, str) or not pali.strip():
            continue
        passages[pid] = item
        if limit is not None and len(passages) >= limit:
            break
    return passages


def create_batches(passages: dict[str, dict[str, Any]], enc: Any, max_tokens: int) -> list[list[str]]:
    """Batch by the actual system prompt + JSON user-message token count."""
    batches: list[list[str]] = []
    current_ids: list[str] = []
    system_tokens = count_tokens(SYSTEM_PROMPT, enc)

    def batch_tokens(ids: list[str]) -> int:
        payload = {pid: passages[pid]["pali"] for pid in ids}
        user_text = json.dumps(payload, ensure_ascii=False, indent=2)
        return system_tokens + count_tokens(user_text, enc)

    for pid in passages:
        candidate_ids = current_ids + [pid]
        if current_ids and batch_tokens(candidate_ids) > max_tokens:
            batches.append(current_ids)
            current_ids = [pid]
        else:
            current_ids = candidate_ids
    if current_ids:
        batches.append(current_ids)
    return batches


def create_batches_for_ids(
    passages: dict[str, dict[str, Any]],
    passage_ids: list[str],
    enc: Any,
    max_tokens: int,
) -> list[list[str]]:
    subset = {pid: passages[pid] for pid in passage_ids}
    return create_batches(subset, enc, max_tokens)


def create_singleton_batches(passage_ids: list[str]) -> list[list[str]]:
    return [[pid] for pid in passage_ids]


def parse_token_budget_list(value: str) -> list[int]:
    budgets = []
    for raw in value.split(","):
        raw = raw.strip()
        if not raw:
            continue
        budget = int(raw)
        if budget <= 0:
            raise ValueError("retry token budgets must be positive integers")
        budgets.append(budget)
    return budgets


def normalized_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[\W_]+", " ", text, flags=re.UNICODE)
    return re.sub(r"\s+", " ", text).strip()


def word_tokens(text: str) -> list[str]:
    return re.findall(r"[a-zāīūḍḷṃṁṅñṇṭ]+", text.lower(), flags=re.UNICODE)


def char_ngrams(text: str, n: int = 5) -> set[str]:
    normalized = normalized_text(text).replace(" ", "")
    if len(normalized) < n:
        return {normalized} if normalized else set()
    return {normalized[i : i + n] for i in range(len(normalized) - n + 1)}


def jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def source_copy_diagnostics(source: str, candidate: str) -> dict[str, Any] | None:
    """Detect untranslated-source leakage without rejecting valid Pali loan terms."""
    source_norm = normalized_text(source)
    candidate_norm = normalized_text(candidate)
    if len(candidate_norm) < 20:
        return None

    seq_ratio = SequenceMatcher(None, source_norm, candidate_norm).ratio()
    char5_jaccard = jaccard(char_ngrams(source), char_ngrams(candidate))
    source_tokens = set(word_tokens(source))
    candidate_tokens = word_tokens(candidate)
    candidate_token_set = set(candidate_tokens)
    overlap_rate = len(source_tokens & candidate_token_set) / max(1, len(candidate_token_set))
    diacritic_count = sum(1 for ch in candidate.lower() if ch in PALI_DIACRITICS)
    english_rate = sum(1 for token in candidate_tokens if token in ENGLISH_FUNCTION_WORDS) / max(
        1, len(candidate_tokens)
    )

    reason = None
    if source_norm == candidate_norm:
        reason = "exact_source_copy"
    elif char5_jaccard >= 0.75:
        reason = "near_source_copy_high_ngram_overlap"
    elif seq_ratio >= 0.88 and char5_jaccard >= 0.65:
        reason = "near_source_copy_high_sequence_similarity"
    elif diacritic_count >= 3 and overlap_rate >= 0.65 and english_rate < 0.18:
        reason = "pali_like_output_high_source_token_overlap"

    if reason is None:
        return None
    return {
        "reason": reason,
        "sequence_similarity": round(seq_ratio, 4),
        "char5_jaccard": round(char5_jaccard, 4),
        "source_token_overlap_rate": round(overlap_rate, 4),
        "candidate_english_function_word_rate": round(english_rate, 4),
        "candidate_pali_diacritic_count": diacritic_count,
    }


def repair_json_text(content: str) -> str | None:
    content = content.strip()
    content = re.sub(r"^```(?:json)?\s*\n?", "", content)
    content = re.sub(r"\n?\s*```$", "", content)

    first = content.find("{")
    last = content.rfind("}")
    if first == -1 or last == -1 or last <= first:
        return None
    content = content[first : last + 1]

    candidates = [content]
    repaired = content.replace('": ""', '": "')
    repaired = re.sub(r'""\s*,', '",', repaired)
    repaired = re.sub(r'""\s*\n', '"\n', repaired)
    repaired = re.sub(r'""\s*}', '"}', repaired)
    repaired = re.sub(r'([.?!,])" "(\w)', r"\1' '\2", repaired)
    repaired = re.sub(r'(\w)" "(\w)', r"\1' '\2", repaired)
    repaired = re.sub(r'," (\w)', r",' \1", repaired)
    repaired = re.sub(r'\." (\w)', r".' \1", repaired)
    repaired = re.sub(r'\. "(\w)', r". '\1", repaired)
    repaired = re.sub(r'(\w): "(\w)', r"\1: '\2", repaired)
    candidates.append(repaired)

    normalized = repaired
    for old, new in [
        ("\u201c", '"'),
        ("\u201d", '"'),
        ("\u2018", "'"),
        ("\u2019", "'"),
        ("\u201e", '"'),
        ("\u201f", '"'),
    ]:
        normalized = normalized.replace(old, new)
    normalized = re.sub(r",\s*}", "}", normalized)
    candidates.append(normalized)

    for candidate in candidates:
        try:
            json.loads(candidate)
            return candidate
        except json.JSONDecodeError:
            continue
    return None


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
        "prompt_tokens": usage.get("prompt_tokens", 0),
        "completion_tokens": usage.get("completion_tokens", 0),
        "total_tokens": usage.get("total_tokens", 0),
        "reasoning_tokens": reasoning_tokens or 0,
        "cost": cost,
    }


def add_usage(total: dict[str, Any], usage: dict[str, Any]) -> None:
    total["total_prompt_tokens"] = total.get("total_prompt_tokens", 0) + usage.get("prompt_tokens", 0)
    total["total_completion_tokens"] = total.get("total_completion_tokens", 0) + usage.get("completion_tokens", 0)
    total["total_reasoning_tokens"] = total.get("total_reasoning_tokens", 0) + usage.get("reasoning_tokens", 0)
    total["total_tokens"] = total.get("total_tokens", 0) + usage.get("total_tokens", 0)
    total["total_cost"] = total.get("total_cost", 0) + (usage.get("cost", 0) or 0)


def call_openrouter(
    api_key: str,
    model: str,
    batch_payload: dict[str, str],
    reasoning_effort: str,
    temperature: float,
    max_tokens: int,
    json_mode: bool,
    timeout: int,
) -> tuple[dict[str, str], dict[str, Any], str]:
    payload: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(batch_payload, ensure_ascii=False, indent=2)},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
        "reasoning": get_reasoning_config(model, reasoning_effort),
    }

    if json_mode:
        payload["response_format"] = {"type": "json_object"}
        payload["plugins"] = [{"id": "response-healing"}]

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": os.environ.get("OPENROUTER_HTTP_REFERER", "https://gitlab.com/"),
        "X-Title": "Pali No-Reference Translation Corpus",
    }
    response = requests.post(OPENROUTER_API_URL, headers=headers, json=payload, timeout=timeout)
    response.raise_for_status()
    data = response.json()
    choices = data.get("choices") or []
    if not choices:
        raise RuntimeError(f"No choices in API response: {json.dumps(data)[:1000]}")

    content = choices[0].get("message", {}).get("content", "")
    if not content:
        raise RuntimeError(f"Empty model response: {json.dumps(data)[:1000]}")

    try:
        translations = json.loads(content)
    except json.JSONDecodeError:
        repaired = repair_json_text(content)
        if repaired is None:
            raise ValueError(f"Could not parse JSON response. Start: {content[:500]!r}")
        translations = json.loads(repaired)

    if not isinstance(translations, dict):
        raise ValueError(f"Expected JSON object, got {type(translations).__name__}")

    cleaned: dict[str, str] = {}
    for key, value in translations.items():
        if isinstance(key, str) and isinstance(value, str):
            cleaned[key] = value.strip()

    return cleaned, normalize_usage(data.get("usage") or {}), data.get("id", "")


def translate_batch_with_retries(
    api_key: str,
    model: str,
    passages: dict[str, dict[str, Any]],
    passage_ids: list[str],
    reasoning_effort: str,
    temperature: float,
    max_tokens: int,
    json_mode: bool,
    timeout: int,
    enc: Any,
    source_copy_max_attempts: int,
    source_copy_retry_batch_tokens: list[int],
    source_copy_single_fallback: bool,
) -> tuple[dict[str, str], dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    remaining = list(passage_ids)
    translated: dict[str, str] = {}
    invalid_by_pid: dict[str, dict[str, Any]] = {}
    terminal_invalid_ids: set[str] = set()
    total_usage = {
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
        "reasoning_tokens": 0,
        "cost": 0,
    }
    attempts_log: list[dict[str, Any]] = []

    for attempt in range(1, MAX_RETRIES + 1):
        if not remaining:
            break

        retry_budget: int | str | None = None
        use_single_fallback = False
        if attempt > 1 and attempt <= 1 + len(source_copy_retry_batch_tokens):
            retry_budget = source_copy_retry_batch_tokens[min(attempt - 2, len(source_copy_retry_batch_tokens) - 1)]
        elif attempt > 1 and source_copy_single_fallback:
            retry_budget = "single-passage"
            use_single_fallback = True
        request_groups = [remaining]
        if use_single_fallback:
            request_groups = create_singleton_batches(remaining)
            print(
                f"    Retry attempt {attempt}: rebatching {len(remaining)} passages "
                f"as {len(request_groups)} one-passage request(s)"
            )
        elif isinstance(retry_budget, int):
            request_groups = create_batches_for_ids(passages, remaining, enc, retry_budget)
            print(
                f"    Retry attempt {attempt}: rebatching {len(remaining)} passages "
                f"under ~{retry_budget} input tokens into {len(request_groups)} request(s)"
            )

        next_remaining: list[str] = []
        try:
            for request_index, request_ids in enumerate(request_groups, start=1):
                payload = {pid: passages[pid]["pali"] for pid in request_ids}
                attempt_temperature = min(2.0, temperature + (0.1 * (attempt - 1)))
                response_translations, usage, response_id = call_openrouter(
                    api_key=api_key,
                    model=model,
                    batch_payload=payload,
                    reasoning_effort=reasoning_effort,
                    temperature=attempt_temperature,
                    max_tokens=max_tokens,
                    json_mode=json_mode,
                    timeout=timeout,
                )
                for key in total_usage:
                    total_usage[key] += usage.get(key, 0) or 0

                valid: dict[str, str] = {}
                too_short: list[str] = []
                source_copy: dict[str, dict[str, Any]] = {}
                terminal_source_copy: dict[str, dict[str, Any]] = {}
                extra = [key for key in response_translations if key not in request_ids]
                for pid in request_ids:
                    value = response_translations.get(pid)
                    if not value or len(value.strip()) < 5:
                        too_short.append(pid)
                        invalid_by_pid[pid] = {
                            "failure_type": "missing_or_too_short",
                            "last_candidate": value or "",
                        }
                        continue

                    diagnostics = source_copy_diagnostics(passages[pid]["pali"], value)
                    if diagnostics is not None:
                        source_copy[pid] = diagnostics
                        invalid_by_pid[pid] = {
                            "failure_type": "source_copy_failure",
                            "diagnostics": diagnostics,
                            "last_candidate": value,
                        }
                        if attempt >= source_copy_max_attempts:
                            terminal_source_copy[pid] = diagnostics
                            terminal_invalid_ids.add(pid)
                        continue

                    valid[pid] = value.strip()
                    invalid_by_pid.pop(pid, None)
                    terminal_invalid_ids.discard(pid)

                translated.update(valid)
                missing = [pid for pid in request_ids if pid not in valid and pid not in terminal_invalid_ids]
                next_remaining.extend(missing)
                attempts_log.append(
                    {
                        "attempt": attempt,
                        "request_index": request_index,
                        "request_count": len(request_groups),
                        "retry_input_token_budget": retry_budget,
                        "temperature": attempt_temperature,
                        "response_id": response_id,
                        "requested": len(request_ids),
                        "valid": len(valid),
                        "retry_passage_ids": missing,
                        "missing_or_too_short": too_short,
                        "source_copy_failures": [
                            {"passage_id": pid, "diagnostics": diagnostics}
                            for pid, diagnostics in source_copy.items()
                        ],
                        "terminal_source_copy_failures": [
                            {"passage_id": pid, "diagnostics": diagnostics}
                            for pid, diagnostics in terminal_source_copy.items()
                        ],
                        "extra_keys": extra[:20],
                        "usage": usage,
                    }
                )

                if extra:
                    print(f"    Warning: discarded {len(extra)} unexpected keys")
                if too_short:
                    print(f"    Warning: {len(too_short)} missing/too-short translations; retrying those only")
                retry_source_copy_count = len(source_copy) - len(terminal_source_copy)
                if retry_source_copy_count:
                    next_budget = None
                    if attempt - 1 < len(source_copy_retry_batch_tokens):
                        next_budget = source_copy_retry_batch_tokens[attempt - 1]
                    if next_budget:
                        budget_text = f" with ~{next_budget} token window"
                    elif source_copy_single_fallback and attempt < source_copy_max_attempts:
                        budget_text = " with one-passage requests"
                    else:
                        budget_text = ""
                    print(
                        f"    Warning: {retry_source_copy_count} source-copy-like outputs; "
                        f"retrying those only{budget_text}"
                    )
                if terminal_source_copy:
                    print(
                        f"    Warning: {len(terminal_source_copy)} source-copy-like outputs; "
                        "recording without further retry"
                    )

            remaining = list(dict.fromkeys(next_remaining))
            if remaining:
                wait = 2 ** attempt
                print(f"    Retry {attempt}/{MAX_RETRIES}: {len(remaining)} remaining after {wait}s")
                time.sleep(wait)

        except requests.HTTPError as exc:
            status = exc.response.status_code if exc.response is not None else "unknown"
            body = exc.response.text[:500] if exc.response is not None else ""
            if attempt >= MAX_RETRIES or (isinstance(status, int) and 400 <= status < 500 and status != 429):
                raise RuntimeError(f"OpenRouter HTTP {status}: {body}") from exc
            wait = 2 ** attempt
            print(f"    HTTP {status}; retry {attempt}/{MAX_RETRIES} after {wait}s")
            time.sleep(wait)
        except (requests.Timeout, requests.ConnectionError, ValueError, RuntimeError) as exc:
            if attempt >= MAX_RETRIES:
                raise
            wait = 2 ** attempt
            print(f"    Error: {exc}; retry {attempt}/{MAX_RETRIES} after {wait}s")
            time.sleep(wait)

    persistent_failures: list[dict[str, Any]] = []
    persistent_ids = list(dict.fromkeys([*terminal_invalid_ids, *remaining]))
    for pid in persistent_ids:
        if pid in translated:
            continue
        failure = invalid_by_pid.get(pid, {"failure_type": "unknown_invalid_translation", "last_candidate": ""})
        persistent_failures.append(
            {
                "passage_id": pid,
                "failure_type": failure.get("failure_type", "unknown_invalid_translation"),
                "diagnostics": failure.get("diagnostics"),
                "pali_excerpt": passages[pid]["pali"][:500],
                "last_candidate_excerpt": (failure.get("last_candidate") or "")[:500],
                "recorded_at": datetime.now().isoformat(),
            }
        )
    if persistent_failures:
        print(f"    Recorded {len(persistent_failures)} persistent invalid translations after retries")

    return translated, total_usage, attempts_log, persistent_failures


def describe_batches(batches: list[list[str]], passages: dict[str, dict[str, Any]], enc: Any) -> dict[str, Any]:
    token_counts = []
    passage_counts = []
    for ids in batches:
        payload = {pid: passages[pid]["pali"] for pid in ids}
        token_counts.append(count_tokens(SYSTEM_PROMPT + "\n" + json.dumps(payload, ensure_ascii=False, indent=2), enc))
        passage_counts.append(len(ids))
    return {
        "batch_count": len(batches),
        "passages_per_batch_min": min(passage_counts) if passage_counts else 0,
        "passages_per_batch_max": max(passage_counts) if passage_counts else 0,
        "passages_per_batch_mean": sum(passage_counts) / len(passage_counts) if passage_counts else 0,
        "input_tokens_per_batch_min": min(token_counts) if token_counts else 0,
        "input_tokens_per_batch_max": max(token_counts) if token_counts else 0,
        "input_tokens_per_batch_mean": sum(token_counts) / len(token_counts) if token_counts else 0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Translate the final Sujato-aligned Pali test corpus via OpenRouter.")
    parser.add_argument("--model", required=True, help="OpenRouter model id, e.g. openai/gpt-5.5")
    parser.add_argument("--reasoning", default="none", choices=VALID_REASONING_LEVELS)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--output", type=Path, default=None, help="Optional exact output path")
    parser.add_argument("--batch-tokens", type=int, default=DEFAULT_BATCH_TOKENS)
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    parser.add_argument("--temperature", type=float, default=0)
    parser.add_argument("--delay", type=float, default=DEFAULT_DELAY)
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--only-band", choices=["low", "middle", "high"], default=None)
    parser.add_argument("--limit", type=int, default=None, help="Optional smoke-test limit")
    parser.add_argument(
        "--source-copy-max-attempts",
        type=int,
        default=None,
        help="Record source-copy outputs after this many attempts. Default is initial attempt plus retry windows.",
    )
    parser.add_argument(
        "--source-copy-retry-batch-tokens",
        default="2000,1000",
        help="Comma-separated input-token budgets for source-copy retries after the initial batch (default: 2000,1000).",
    )
    parser.add_argument(
        "--no-source-copy-single-fallback",
        action="store_true",
        help="Disable final one-passage-per-call fallback for source-copy retries.",
    )
    parser.add_argument("--no-json-mode", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Build batches and exit without API calls")
    args = parser.parse_args()
    source_copy_retry_batch_tokens = parse_token_budget_list(args.source_copy_retry_batch_tokens)
    source_copy_single_fallback = not args.no_source_copy_single_fallback
    if args.source_copy_max_attempts is None:
        args.source_copy_max_attempts = 1 + len(source_copy_retry_batch_tokens) + int(source_copy_single_fallback)
    if args.source_copy_max_attempts < 1:
        raise ValueError("--source-copy-max-attempts must be at least 1")

    load_local_dotenv(PACKAGE_ROOT / ".env")
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key and not args.dry_run:
        print(f"Error: OPENROUTER_API_KEY is not set. Put it in the environment or {PACKAGE_ROOT / '.env'}")
        sys.exit(1)

    input_path = args.input if args.input.is_absolute() else (PACKAGE_ROOT / args.input)
    output_dir = args.output_dir if args.output_dir.is_absolute() else (PACKAGE_ROOT / args.output_dir)
    if args.output:
        output_path = args.output if args.output.is_absolute() else (PACKAGE_ROOT / args.output)
    else:
        suffix = f"_band-{args.only_band}" if args.only_band else ""
        limit_suffix = f"_limit-{args.limit}" if args.limit is not None else ""
        output_path = output_dir / f"{sanitize_model_name(args.model)}_reasoning-{args.reasoning}{suffix}{limit_suffix}.json"

    passages = load_passages(input_path, only_band=args.only_band, limit=args.limit)
    if not passages:
        raise RuntimeError("No passages selected.")

    existing = load_existing_output(output_path)
    existing_translations = existing.get("translations", {}) if isinstance(existing, dict) else {}
    if not isinstance(existing_translations, dict):
        raise RuntimeError(f"Existing output has invalid translations field: {output_path}")
    existing_failures = existing.get("translation_failures", []) if isinstance(existing, dict) else []
    if not isinstance(existing_failures, list):
        raise RuntimeError(f"Existing output has invalid translation_failures field: {output_path}")

    failed_ids = {item.get("passage_id") for item in existing_failures if isinstance(item, dict)}
    failed_ids.discard(None)
    completed_ids = set(existing_translations) | failed_ids
    remaining_passages = {pid: item for pid, item in passages.items() if pid not in completed_ids}

    enc = tokenizer()
    batches = create_batches(remaining_passages, enc, args.batch_tokens)
    batch_summary = describe_batches(batches, remaining_passages, enc)
    reasoning_config = get_reasoning_config(args.model, args.reasoning)

    print("=" * 72)
    print("Pali translation run")
    print(f"Model: {args.model}")
    print(f"Input: {input_path}")
    print(f"Output: {output_path}")
    print(f"Selected passages: {len(passages):,}")
    print(f"Already completed: {len(existing_translations):,} translations + {len(failed_ids):,} recorded failures")
    print(f"Remaining: {len(remaining_passages):,}")
    print(f"Reasoning request: {reasoning_config}")
    print(f"Batch token target: {args.batch_tokens:,}")
    print("Retry temperature policy: base temperature + 0.1 per retry attempt")
    print(
        "Source-copy retry policy: "
        f"max_attempts={args.source_copy_max_attempts}, "
        f"retry_token_windows={source_copy_retry_batch_tokens}, "
        f"single_fallback={source_copy_single_fallback}"
    )
    if batches:
        print(
            "Batches: "
            f"{batch_summary['batch_count']:,}; "
            f"passages/batch min={batch_summary['passages_per_batch_min']}, "
            f"max={batch_summary['passages_per_batch_max']}, "
            f"mean={batch_summary['passages_per_batch_mean']:.1f}; "
            f"input tokens/batch mean={batch_summary['input_tokens_per_batch_mean']:.0f}"
        )
    print("=" * 72)

    if args.dry_run:
        print("Dry run only. No API calls made.")
        return

    if not batches:
        print("All selected passages are already translated or recorded as persistent failures.")
        return

    results = existing if existing else {}
    results.setdefault(
        "metadata",
        {
            "model": args.model,
            "reasoning_effort": args.reasoning,
            "reasoning_request_config": reasoning_config,
            "reasoning_policy": "Request none where supported; Gemini receives minimal because OpenRouter maps Gemini thinking levels differently. Reasoning output is excluded.",
            "temperature": args.temperature,
            "max_tokens": args.max_tokens,
            "batch_tokens": args.batch_tokens,
            "source_copy_max_attempts": args.source_copy_max_attempts,
            "source_copy_retry_batch_tokens": source_copy_retry_batch_tokens,
            "source_copy_single_fallback": source_copy_single_fallback,
            "json_mode": not args.no_json_mode,
            "input_file": (input_path.relative_to(PACKAGE_ROOT).as_posix() if input_path.is_relative_to(PACKAGE_ROOT) else input_path.as_posix()),
            "selected_novelty_band": args.only_band,
            "limit": args.limit,
            "selected_passages": len(passages),
            "system_prompt": SYSTEM_PROMPT,
            "note": "Only Pali source passages are sent to the translator model; Sujato translations remain local for later analysis.",
            "started_at": datetime.now().isoformat(),
        },
    )
    results["metadata"]["source_copy_max_attempts"] = args.source_copy_max_attempts
    results["metadata"]["source_copy_retry_batch_tokens"] = source_copy_retry_batch_tokens
    results["metadata"]["source_copy_single_fallback"] = source_copy_single_fallback
    results.setdefault("translations", {})
    results.setdefault("translation_failures", [])
    results.setdefault(
        "usage",
        {
            "total_prompt_tokens": 0,
            "total_completion_tokens": 0,
            "total_reasoning_tokens": 0,
            "total_tokens": 0,
            "total_cost": 0,
        },
    )
    results.setdefault("batch_log", [])

    start_time = time.time()
    processed_this_run = 0

    try:
        for batch_idx, batch_ids in enumerate(batches, start=1):
            done_before_batch = len(completed_ids) + processed_this_run
            progress = 100 * done_before_batch / len(passages)
            payload_tokens = count_tokens(
                SYSTEM_PROMPT
                + "\n"
                + json.dumps({pid: remaining_passages[pid]["pali"] for pid in batch_ids}, ensure_ascii=False, indent=2),
                enc,
            )
            print(
                f"[{batch_idx}/{len(batches)}] "
                f"{done_before_batch:,}/{len(passages):,} ({progress:.1f}%) "
                f"{len(batch_ids)} passages, ~{payload_tokens} input tokens ..."
            )

            translations, usage, attempts_log, persistent_failures = translate_batch_with_retries(
                api_key=api_key or "",
                model=args.model,
                passages=remaining_passages,
                passage_ids=batch_ids,
                reasoning_effort=args.reasoning,
                temperature=args.temperature,
                max_tokens=args.max_tokens,
                json_mode=not args.no_json_mode,
                timeout=args.timeout,
                enc=enc,
                source_copy_max_attempts=args.source_copy_max_attempts,
                source_copy_retry_batch_tokens=source_copy_retry_batch_tokens,
                source_copy_single_fallback=source_copy_single_fallback,
            )

            results["translations"].update(translations)
            results["translation_failures"].extend(persistent_failures)
            add_usage(results["usage"], usage)
            processed_this_run += len(translations) + len(persistent_failures)

            batch_entry = {
                "batch_index": len(results["batch_log"]) + 1,
                "session_batch_index": batch_idx,
                "passage_ids": batch_ids,
                "translated": len(translations),
                "persistent_failures": len(persistent_failures),
                "input_token_estimate": payload_tokens,
                "usage": usage,
                "attempts": attempts_log,
                "finished_at": datetime.now().isoformat(),
            }
            results["batch_log"].append(batch_entry)
            results["metadata"]["last_updated"] = datetime.now().isoformat()
            results["metadata"]["completed_passages"] = len(results["translations"])
            results["metadata"]["failed_passages"] = len(results["translation_failures"])
            write_json(output_path, results)

            cost_text = ""
            if usage.get("cost"):
                cost_text = f", cost=${usage['cost']:.6f}"
            reasoning_text = ""
            if usage.get("reasoning_tokens"):
                reasoning_text = f", reasoning={usage['reasoning_tokens']}"
            print(
                f"    saved {len(translations)} translations"
                f"{f', recorded {len(persistent_failures)} persistent failures' if persistent_failures else ''}; "
                f"tokens={usage.get('total_tokens', 0)} "
                f"(prompt={usage.get('prompt_tokens', 0)}, completion={usage.get('completion_tokens', 0)}"
                f"{reasoning_text}){cost_text}"
            )
            print(
                f"    cumulative: {len(results['translations']):,} translations + "
                f"{len(results['translation_failures']):,} failures / {len(passages):,}; "
                f"tokens={results['usage'].get('total_tokens', 0):,}; "
                f"cost=${results['usage'].get('total_cost', 0):.6f}"
            )

            if batch_idx < len(batches) and args.delay > 0:
                time.sleep(args.delay)

    except KeyboardInterrupt:
        print(f"\nInterrupted. Progress is saved in {output_path}")
        print("Resume by running the same command again.")
        sys.exit(130)
    except Exception as exc:
        print(f"\nStopped after error: {exc}")
        print(f"Progress is saved in {output_path}")
        print("Resume by running the same command again.")
        sys.exit(1)

    elapsed = time.time() - start_time
    print("=" * 72)
    print("Translation complete")
    print(
        f"Completed passages: {len(results['translations']):,} translations + "
        f"{len(results['translation_failures']):,} failures / {len(passages):,}"
    )
    print(f"Elapsed this run: {elapsed/60:.1f} minutes")
    print(f"Total tokens: {results['usage'].get('total_tokens', 0):,}")
    print(f"Prompt tokens: {results['usage'].get('total_prompt_tokens', 0):,}")
    print(f"Completion tokens: {results['usage'].get('total_completion_tokens', 0):,}")
    print(f"Reasoning tokens: {results['usage'].get('total_reasoning_tokens', 0):,}")
    if results["usage"].get("total_cost"):
        print(f"OpenRouter reported cost: ${results['usage']['total_cost']:.6f}")
    else:
        print("OpenRouter did not report dollar cost in usage; token counts were saved.")
    print(f"Output: {output_path}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Embed the final Pali/Sujato/model-translation corpus via OpenRouter.

The script is resumable. It stores one row per text in SQLite, keyed by
embedding model + text source + passage id. If stopped, rerunning skips rows
whose text hash already matches the current corpus/translation files.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sqlite3
import sys
import time
from array import array
from datetime import datetime
from pathlib import Path
from typing import Any

try:
    import requests
except ImportError:
    print("Error: requests is not installed. Run: pip install requests")
    sys.exit(1)


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CORPUS = PACKAGE_ROOT / "corpus_sampling" / "final_sujato_test_corpus.json"
DEFAULT_TRANSLATION_DIR = PACKAGE_ROOT / "translation" / "outputs"
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "final_corpus_embeddings.sqlite"
DEFAULT_MODEL = "google/gemini-embedding-2-preview"
OPENROUTER_API_URL = "https://openrouter.ai/api/v1/embeddings"

TRANSLATION_FILES = {
    "deepseek": "deepseek-deepseek-v4-pro_reasoning-none.json",
    "qwen": "qwen-qwen3.6-plus_reasoning-none.json",
    "grok": "x-ai-grok-4.3_reasoning-none.json",
}


def load_dotenv_upwards(start: Path) -> None:
    """Load the first .env files found from test root upward, without overriding env."""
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


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sanitize_model_name(model: str) -> str:
    return re.sub(r'[/\\:*?"<>|]+', "-", model).strip("-")


def vector_to_blob(vector: list[float]) -> bytes:
    return array("f", vector).tobytes()


def init_db(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS embeddings (
            embedding_model TEXT NOT NULL,
            item_key TEXT NOT NULL,
            passage_id TEXT NOT NULL,
            text_type TEXT NOT NULL,
            source_model TEXT,
            text_sha256 TEXT NOT NULL,
            dim INTEGER NOT NULL,
            vector_f32 BLOB NOT NULL,
            created_at TEXT NOT NULL,
            PRIMARY KEY (embedding_model, item_key)
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS metadata (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS api_batches (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            embedding_model TEXT NOT NULL,
            created_at TEXT NOT NULL,
            batch_size INTEGER NOT NULL,
            prompt_tokens INTEGER,
            total_tokens INTEGER,
            cost REAL,
            response_id TEXT
        )
        """
    )
    return conn


def set_metadata(conn: sqlite3.Connection, key: str, value: Any) -> None:
    conn.execute(
        "INSERT OR REPLACE INTO metadata(key, value) VALUES (?, ?)",
        (key, json.dumps(value, ensure_ascii=False)),
    )


def load_translation_texts(path: Path) -> tuple[dict[str, str], dict[str, str]]:
    """Return saved translations plus failed last-candidate excerpts by passage id."""
    data = read_json(path)
    translations = data.get("translations", {})
    if not isinstance(translations, dict):
        raise RuntimeError(f"Expected translations object in {path}")

    failure_texts: dict[str, str] = {}
    failures = data.get("translation_failures", [])
    if isinstance(failures, list):
        for failure in failures:
            if not isinstance(failure, dict):
                continue
            passage_id = failure.get("passage_id")
            text = failure.get("last_candidate_excerpt") or failure.get("pali_excerpt")
            if isinstance(passage_id, str) and isinstance(text, str) and text.strip():
                failure_texts[passage_id] = text.strip()
    return {str(k): str(v) for k, v in translations.items()}, failure_texts


def build_tasks(corpus_path: Path, translation_dir: Path, include_types: set[str]) -> list[dict[str, str]]:
    data = read_json(corpus_path)
    passages = data.get("passages")
    if not isinstance(passages, list):
        raise RuntimeError(f"Expected top-level passages list in {corpus_path}")

    tasks: list[dict[str, str]] = []
    passage_ids = []
    for item in passages:
        passage_id = item.get("passage_id")
        if not isinstance(passage_id, str):
            continue
        passage_ids.append(passage_id)
        if "pali" in include_types:
            tasks.append(
                {
                    "item_key": f"pali:{passage_id}",
                    "passage_id": passage_id,
                    "text_type": "pali",
                    "source_model": "",
                    "text": str(item.get("pali", "")),
                }
            )
        if "sujato" in include_types:
            tasks.append(
                {
                    "item_key": f"sujato:{passage_id}",
                    "passage_id": passage_id,
                    "text_type": "sujato",
                    "source_model": "",
                    "text": str(item.get("sujato", "")),
                }
            )

    for source_model, filename in TRANSLATION_FILES.items():
        if source_model not in include_types:
            continue
        translations, failure_texts = load_translation_texts(translation_dir / filename)
        for passage_id in passage_ids:
            text = translations.get(passage_id)
            text_type = "translation"
            if text is None:
                text = failure_texts.get(passage_id)
                text_type = "translation_failure_candidate"
            if text is None:
                raise RuntimeError(f"{source_model} has neither translation nor failure candidate for {passage_id}")
            tasks.append(
                {
                    "item_key": f"{source_model}:{passage_id}",
                    "passage_id": passage_id,
                    "text_type": text_type,
                    "source_model": source_model,
                    "text": str(text),
                }
            )

    return [task for task in tasks if task["text"].strip()]


def existing_hashes(conn: sqlite3.Connection, embedding_model: str) -> dict[str, str]:
    rows = conn.execute(
        "SELECT item_key, text_sha256 FROM embeddings WHERE embedding_model = ?",
        (embedding_model,),
    ).fetchall()
    return {str(item_key): str(text_hash) for item_key, text_hash in rows}


def get_embeddings(api_key: str, texts: list[str], model: str) -> tuple[list[list[float]], dict[str, Any], str | None]:
    response = requests.post(
        OPENROUTER_API_URL,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": os.environ.get("OPENROUTER_HTTP_REFERER", "https://gitlab.com/"),
            "X-Title": "Pali No-Reference Error Risk",
        },
        json={"model": model, "input": texts},
        timeout=180,
    )
    try:
        response.raise_for_status()
    except requests.exceptions.HTTPError as exc:
        body = response.text[:1000] if response.text else ""
        raise RuntimeError(f"OpenRouter HTTP {response.status_code}: {body}") from exc

    data = response.json()
    embeddings: list[list[float] | None] = [None] * len(texts)
    for item in data.get("data", []):
        embeddings[item["index"]] = item["embedding"]
    if any(embedding is None for embedding in embeddings):
        raise RuntimeError("Embedding response was missing one or more vectors")
    return [embedding for embedding in embeddings if embedding is not None], data.get("usage", {}) or {}, data.get("id")


def embed_with_retry(
    api_key: str,
    texts: list[str],
    model: str,
    max_retries: int,
) -> tuple[list[list[float]], dict[str, Any], str | None]:
    last_error: Exception | None = None
    for attempt in range(max_retries):
        try:
            return get_embeddings(api_key, texts, model)
        except Exception as exc:
            last_error = exc
            message = str(exc)
            permanent_batch_error = any(code in message for code in ["HTTP 400", "HTTP 413", "HTTP 422"])
            if permanent_batch_error and len(texts) > 1:
                raise
            wait = min(60, 2 ** attempt)
            print(f"    Error: {message[:300]}")
            print(f"    retry {attempt + 1}/{max_retries} after {wait}s")
            time.sleep(wait)
    raise RuntimeError(f"Embedding failed after {max_retries} attempts: {last_error}")


def embed_batch_adaptive(
    api_key: str,
    tasks: list[dict[str, str]],
    model: str,
    max_retries: int,
) -> tuple[list[tuple[dict[str, str], list[float]]], list[dict[str, Any]]]:
    texts = [task["text"] for task in tasks]
    try:
        vectors, usage, response_id = embed_with_retry(api_key, texts, model, max_retries)
        batch_usage = [{**usage, "batch_size": len(tasks), "response_id": response_id}]
        return list(zip(tasks, vectors)), batch_usage
    except Exception as exc:
        message = str(exc)
        splittable = any(code in message for code in ["HTTP 400", "HTTP 413", "HTTP 422"])
        if splittable and len(tasks) > 1:
            mid = len(tasks) // 2
            print(f"    Batch rejected; splitting {len(tasks)} into {mid}+{len(tasks) - mid}")
            left, left_usage = embed_batch_adaptive(api_key, tasks[:mid], model, max_retries)
            right, right_usage = embed_batch_adaptive(api_key, tasks[mid:], model, max_retries)
            return left + right, left_usage + right_usage
        raise


def save_vectors(
    conn: sqlite3.Connection,
    embedding_model: str,
    rows: list[tuple[dict[str, str], list[float]]],
    usage_rows: list[dict[str, Any]],
) -> None:
    now = datetime.now().isoformat()
    with conn:
        for task, vector in rows:
            conn.execute(
                """
                INSERT OR REPLACE INTO embeddings
                    (embedding_model, item_key, passage_id, text_type, source_model,
                     text_sha256, dim, vector_f32, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    embedding_model,
                    task["item_key"],
                    task["passage_id"],
                    task["text_type"],
                    task["source_model"],
                    sha256_text(task["text"]),
                    len(vector),
                    vector_to_blob(vector),
                    now,
                ),
            )
        for usage in usage_rows:
            conn.execute(
                """
                INSERT INTO api_batches
                    (embedding_model, created_at, batch_size, prompt_tokens, total_tokens, cost, response_id)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    embedding_model,
                    now,
                    int(usage.get("batch_size") or 0),
                    usage.get("prompt_tokens"),
                    usage.get("total_tokens"),
                    usage.get("cost"),
                    usage.get("response_id"),
                ),
            )


def parse_types(raw: str) -> set[str]:
    valid = {"pali", "sujato", "deepseek", "qwen", "grok"}
    values = {part.strip().lower() for part in raw.split(",") if part.strip()}
    unknown = values - valid
    if unknown:
        raise argparse.ArgumentTypeError(f"Unknown types: {', '.join(sorted(unknown))}")
    return values or valid


def main() -> None:
    parser = argparse.ArgumentParser(description="Embed the final no-reference test corpus through OpenRouter.")
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"OpenRouter embedding model (default: {DEFAULT_MODEL})")
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    parser.add_argument("--translation-dir", type=Path, default=DEFAULT_TRANSLATION_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--types", type=parse_types, default=parse_types("pali,sujato,deepseek,qwen,grok"))
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--delay", type=float, default=0.2)
    parser.add_argument("--max-retries", type=int, default=5)
    parser.add_argument("--limit", type=int, default=None, help="Debug only: embed first N pending tasks")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if args.batch_size <= 0:
        raise SystemExit("--batch-size must be positive")

    load_dotenv_upwards(PACKAGE_ROOT)
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key and not args.dry_run:
        raise SystemExit("OPENROUTER_API_KEY not found in environment or local/parent .env")

    conn = init_db(args.output)
    model_slug = sanitize_model_name(args.model)
    tasks = build_tasks(args.corpus, args.translation_dir, args.types)
    current_hashes = {task["item_key"]: sha256_text(task["text"]) for task in tasks}
    stored_hashes = existing_hashes(conn, args.model)
    pending = [task for task in tasks if stored_hashes.get(task["item_key"]) != current_hashes[task["item_key"]]]
    if args.limit is not None:
        pending = pending[: args.limit]

    set_metadata(
        conn,
        f"run_config:{model_slug}",
        {
            "embedding_model": args.model,
            "corpus": str(args.corpus),
            "translation_dir": str(args.translation_dir),
            "types": sorted(args.types),
            "task_count": len(tasks),
            "last_started_at": datetime.now().isoformat(),
            "storage": "float32 vectors in SQLite BLOBs",
            "failure_policy": "For translation failures, embed the recorded last candidate excerpt if available.",
        },
    )
    conn.commit()

    completed = len(tasks) - len(pending)
    total_batches = math.ceil(len(pending) / args.batch_size) if pending else 0
    print("=" * 72)
    print("Final corpus embedding run")
    print(f"Model: {args.model}")
    print(f"Output DB: {args.output}")
    print(f"Text types: {', '.join(sorted(args.types))}")
    print(f"Total tasks: {len(tasks):,}")
    print(f"Already complete/current: {completed:,}")
    print(f"Pending: {len(pending):,}")
    print(f"Batch size: {args.batch_size}")
    print("=" * 72)

    if args.dry_run:
        print("Dry run only. First pending tasks:")
        for task in pending[:10]:
            print(f"  {task['item_key']} ({len(task['text'])} chars)")
        return

    for batch_index, start in enumerate(range(0, len(pending), args.batch_size), start=1):
        batch = pending[start : start + args.batch_size]
        end = min(start + len(batch), len(pending))
        chars = sum(len(task["text"]) for task in batch)
        print(
            f"[{batch_index}/{total_batches}] embedding pending {end:,}/{len(pending):,} "
            f"({len(batch)} texts, {chars:,} chars)"
        )
        rows, usage_rows = embed_batch_adaptive(api_key, batch, args.model, args.max_retries)
        save_vectors(conn, args.model, rows, usage_rows)
        dim = len(rows[0][1]) if rows else 0
        cost = sum(float(usage.get("cost") or 0.0) for usage in usage_rows)
        tokens = sum(int(usage.get("total_tokens") or 0) for usage in usage_rows)
        print(f"    saved {len(rows)} vectors; dim={dim}; tokens={tokens}; cost=${cost:.6f}")
        if end < len(pending) and args.delay > 0:
            time.sleep(args.delay)

    final_count = conn.execute(
        "SELECT COUNT(*) FROM embeddings WHERE embedding_model = ?",
        (args.model,),
    ).fetchone()[0]
    print("\nDone.")
    print(f"Stored vectors for {args.model}: {final_count:,}")
    print(f"SQLite DB: {args.output}")


if __name__ == "__main__":
    main()

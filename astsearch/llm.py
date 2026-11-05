"""OpenAI-compatible chat client with a disk cache, token accounting and a spend cap.

Calls are keyed on (model, messages, temperature, max_tokens, sample_key), so reruns replay for free
and conditions that issue identical prompts share samples (common random numbers across conditions).
With `offline=True` a cache miss raises instead of calling the API.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

from .paths import LLM_CACHE, ROOT

DEFAULT_MODEL = "google/gemma-4-12B-it"

# USD per 1M (input, output) tokens, used only for the spend cap. Deliberately high: the provider
# publishes no Gemma price. Unknown models fall back to an even higher estimate.
PRICES = {DEFAULT_MODEL: (0.20, 0.60)}
FALLBACK_PRICE = (1.00, 4.00)
BUDGET_CHECK_EVERY = 100
REQUEST_TIMEOUT_S = 300     # long enough for a full rule-writing response at ~30 tokens/s


class BudgetExceeded(RuntimeError):
    pass


class CacheMiss(RuntimeError):
    pass


@dataclass
class Usage:
    calls: int = 0
    cached_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0

    def add(self, other: "Usage") -> None:
        self.calls += other.calls
        self.cached_calls += other.cached_calls
        self.prompt_tokens += other.prompt_tokens
        self.completion_tokens += other.completion_tokens

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


class _Cache:
    """Thread-safe sqlite key/value store of responses. Every row is one paid call."""

    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(path, check_same_thread=False)
        self._conn.execute("CREATE TABLE IF NOT EXISTS kv (k TEXT PRIMARY KEY, v TEXT)")
        self._lock = threading.Lock()

    def get(self, k: str) -> dict | None:
        with self._lock:
            row = self._conn.execute("SELECT v FROM kv WHERE k=?", (k,)).fetchone()
        return json.loads(row[0]) if row else None

    def put(self, k: str, v: dict) -> None:
        with self._lock:
            self._conn.execute("INSERT OR REPLACE INTO kv VALUES (?, ?)", (k, json.dumps(v)))
            self._conn.commit()

    def tokens_by_model(self) -> list[tuple[str, int, int]]:
        """(model, prompt tokens, completion tokens). Rows without a model predate per-model tracking."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT json_extract(v,'$.model'), SUM(json_extract(v,'$.pt')), SUM(json_extract(v,'$.ct')) "
                "FROM kv GROUP BY 1").fetchall()
        return [(model or DEFAULT_MODEL, pt or 0, ct or 0) for model, pt, ct in rows]


@dataclass
class LLMClient:
    model: str = DEFAULT_MODEL
    cache_path: Path = LLM_CACHE
    spend_cap_usd: float = 14.0
    offline: bool = False
    usage: Usage = field(default_factory=Usage)

    def __post_init__(self):
        load_dotenv(ROOT / ".env")
        self._client = None if self.offline else OpenAI(max_retries=6, timeout=REQUEST_TIMEOUT_S)
        self._cache = _Cache(Path(self.cache_path))
        self._lock = threading.Lock()
        self._in_flight: dict[str, threading.Lock] = {}
        self._calls_since_check = 0

    def spent_usd(self) -> float:
        total = 0.0
        for model, pt, ct in self._cache.tokens_by_model():
            price_in, price_out = PRICES.get(model, FALLBACK_PRICE)
            total += (pt * price_in + ct * price_out) / 1e6
        return total

    def _check_budget(self) -> None:
        with self._lock:
            self._calls_since_check += 1
            if self._calls_since_check < BUDGET_CHECK_EVERY:
                return
            self._calls_since_check = 0
        if self.spent_usd() > self.spend_cap_usd:
            raise BudgetExceeded(f"Spend cap ${self.spend_cap_usd} reached")

    def chat(self, messages: list[dict], *, temperature: float = 0.7, max_tokens: int = 256,
             sample_key: str = "0") -> tuple[str, Usage]:
        """Return (text, usage). Cached calls report their original token counts, so token metrics are
        identical across reruns, but they cost nothing."""
        payload = dict(model=self.model, messages=messages, temperature=temperature,
                       max_tokens=max_tokens, sample_key=sample_key)
        key = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
        # Single flight: without this, concurrent identical prompts each get their own sample and the
        # cache keeps only the last, so the losing run can no longer be replayed.
        with self._in_flight.setdefault(key, threading.Lock()):
            hit = self._cache.get(key)
            if hit is not None:
                return hit["text"], self._record(Usage(1, 1, hit["pt"], hit["ct"]))
            if self.offline:
                raise CacheMiss(f"offline mode: no cached response for {key[:12]}")

            self._check_budget()
            response = self._client.chat.completions.create(model=self.model, messages=messages,
                                                            temperature=temperature, max_tokens=max_tokens)
            text = response.choices[0].message.content or ""
            pt, ct = response.usage.prompt_tokens, response.usage.completion_tokens
            self._cache.put(key, {"text": text, "pt": pt, "ct": ct, "model": self.model})
            return text, self._record(Usage(1, 0, pt, ct))

    def _record(self, usage: Usage) -> Usage:
        with self._lock:
            self.usage.add(usage)
        return usage


class NullLLM:
    """Answers nothing, so LATS runs on its proposers and default values alone. Used for zero-token controls."""

    usage = Usage()

    def chat(self, messages: list[dict], **_) -> tuple[str, Usage]:
        return "", Usage(1, 1)

    def spent_usd(self) -> float:
        return 0.0

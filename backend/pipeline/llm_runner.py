"""Rate-limited LLM runner with transient 429 backoff and Gemini -> Groq fallback."""

from __future__ import annotations

import logging
import random
import threading
import time
from typing import Any, Callable, TypeVar

from agents.serach_agent.llm_client import LLMChoice, run_with_llm_fallback
from pipeline.config import (
    PIPELINE_LLM_CONCURRENCY,
    PIPELINE_LLM_MAX_RETRIES,
    PIPELINE_LLM_MAX_RPM,
)

logger = logging.getLogger(__name__)
T = TypeVar("T")


def _is_transient_rate_error(exc: Exception) -> bool:
    """Return True if exception looks like a rate limit (429) or transient timeout."""
    msg = str(exc).lower()
    return any(
        token in msg
        for token in ("429", "rate limit", "ratelimit", "quota", "resource_exhausted", "timeout")
    )


class RateLimitedLLMRunner:
    """Coordinates concurrent LLM calls across pipeline stages with RPM pacing and metrics."""

    def __init__(
        self,
        max_concurrency: int = PIPELINE_LLM_CONCURRENCY,
        max_rpm: int = PIPELINE_LLM_MAX_RPM,
        max_retries: int = PIPELINE_LLM_MAX_RETRIES,
    ) -> None:
        self._semaphore = threading.Semaphore(max(1, max_concurrency))
        self._min_interval = (60.0 / max_rpm) if max_rpm > 0 else 0.0
        self._max_retries = max(0, max_retries)
        self._pace_lock = threading.Lock()
        self._last_call_ts = 0.0

        self._metrics_lock = threading.Lock()
        self._metrics: dict[str, Any] = {
            "total_calls": 0,
            "gemini_calls": 0,
            "groq_calls": 0,
            "retries": 0,
            "errors": 0,
            "total_llm_seconds": 0.0,
        }

    def _pace(self) -> None:
        """Space out LLM requests slightly so concurrent workers don't burst past RPM."""
        if self._min_interval <= 0:
            return
        with self._pace_lock:
            now = time.monotonic()
            wait_for = self._min_interval - (now - self._last_call_ts)
            if wait_for > 0:
                time.sleep(wait_for)
            self._last_call_ts = time.monotonic()

    @property
    def metrics(self) -> dict[str, Any]:
        """Return a snapshot of LLM call counts and latency."""
        with self._metrics_lock:
            snap = dict(self._metrics)
            snap["total_llm_seconds"] = round(snap["total_llm_seconds"], 2)
            return snap

    def __call__(self, run_fn: Callable[[LLMChoice], T]) -> tuple[T, LLMChoice]:
        """Execute run_fn with semaphore, RPM pacing, transient retries, and Groq fallback."""
        with self._semaphore:
            self._pace()
            started = time.monotonic()

            attempt = 0
            while True:
                try:
                    result, choice = run_with_llm_fallback(run_fn)
                    elapsed = time.monotonic() - started
                    with self._metrics_lock:
                        self._metrics["total_calls"] += 1
                        self._metrics["total_llm_seconds"] += elapsed
                        if choice.provider == "gemini":
                            self._metrics["gemini_calls"] += 1
                        elif choice.provider == "groq":
                            self._metrics["groq_calls"] += 1
                    return result, choice
                except Exception as exc:
                    if attempt < self._max_retries and _is_transient_rate_error(exc):
                        attempt += 1
                        backoff = (1.5 * attempt) + random.uniform(0.1, 0.6)
                        logger.warning(
                            "Transient LLM error (%s). Retrying attempt %d/%d in %.1fs...",
                            exc,
                            attempt,
                            self._max_retries,
                            backoff,
                        )
                        with self._metrics_lock:
                            self._metrics["retries"] += 1
                        time.sleep(backoff)
                        continue

                    with self._metrics_lock:
                        self._metrics["errors"] += 1
                    raise

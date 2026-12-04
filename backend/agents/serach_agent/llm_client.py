"""LLM client builder with Gemini as primary provider and Groq as automatic fallback."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Callable, TypeVar

from crewai import LLM

from agents.serach_agent.config import (
    GEMINI_API_KEY,
    GEMINI_MODEL,
    GROQ_API_KEY,
    GROQ_MODEL,
    LLM_FALLBACK_ENABLED,
)

logger = logging.getLogger(__name__)
T = TypeVar("T")


@dataclass(frozen=True)
class LLMChoice:
    """Represents a configured LLM instance along with its provider/model labels."""

    provider: str
    model_name: str
    llm: Any


def _ensure_prefix(model_name: str, prefix: str) -> str:
    """Ensure LiteLLM/CrewAI provider prefix (e.g. 'groq/' or 'gemini/') is present."""
    cleaned = model_name.strip()
    if "/" in cleaned and cleaned.startswith(f"{prefix}/"):
        return cleaned
    # Allow nested Groq model IDs like 'qwen/qwen3-32b' -> 'groq/qwen/qwen3-32b'
    if not cleaned.startswith(f"{prefix}/"):
        return f"{prefix}/{cleaned}"
    return cleaned


def build_llm(
    provider: str,
    groq_api_key: str | None = None,
    groq_model: str | None = None,
    gemini_api_key: str | None = None,
    gemini_model: str | None = None,
) -> LLMChoice:
    """Build a CrewAI LLM instance for either 'groq' or 'gemini'."""
    selected = provider.strip().lower()

    if selected == "groq":
        key = groq_api_key if groq_api_key is not None else GROQ_API_KEY
        if not key:
            raise ValueError("GROQ_API_KEY is not set.")
        model_name = _ensure_prefix(groq_model or GROQ_MODEL, "groq")
        llm = LLM(model=model_name, api_key=key, temperature=0.1)
        return LLMChoice(provider="groq", model_name=model_name, llm=llm)

    if selected == "gemini":
        key = gemini_api_key if gemini_api_key is not None else GEMINI_API_KEY
        if not key:
            raise ValueError("GEMINI_API_KEY is not set.")
        model_name = _ensure_prefix(gemini_model or GEMINI_MODEL, "gemini")
        llm = LLM(model=model_name, api_key=key, temperature=0.2)
        return LLMChoice(provider="gemini", model_name=model_name, llm=llm)

    raise ValueError(f"Unsupported provider '{provider}'. Expected 'groq' or 'gemini'.")


def run_with_llm_fallback(
    run_fn: Callable[[LLMChoice], T],
    groq_api_key: str | None = None,
    groq_model: str | None = None,
    gemini_api_key: str | None = None,
    gemini_model: str | None = None,
    fallback_enabled: bool | None = None,
    llm_factory: Callable[..., LLMChoice] = build_llm,
) -> tuple[T, LLMChoice]:
    """Execute run_fn using Gemini first, falling back to Groq on failure.

    Returns (result, used_llm_choice).
    """
    gem_key = gemini_api_key if gemini_api_key is not None else GEMINI_API_KEY
    g_key = groq_api_key if groq_api_key is not None else GROQ_API_KEY
    allow_fallback = LLM_FALLBACK_ENABLED if fallback_enabled is None else fallback_enabled

    if not gem_key and not (allow_fallback and g_key):
        raise ValueError(
            "No LLM API key available. Set GEMINI_API_KEY (primary) or GROQ_API_KEY (fallback) in .env."
        )

    # Try primary provider (Gemini) if key is configured
    if gem_key:
        primary_choice = llm_factory(
            "gemini",
            groq_api_key=g_key,
            groq_model=groq_model,
            gemini_api_key=gem_key,
            gemini_model=gemini_model,
        )
        try:
            result = run_fn(primary_choice)
            return result, primary_choice
        except Exception as exc:
            if not (allow_fallback and g_key):
                raise
            logger.warning(
                "Gemini execution failed (%s). Falling back to Groq...",
                exc,
            )

    # Fallback path (Groq)
    fallback_choice = llm_factory(
        "groq",
        groq_api_key=g_key,
        groq_model=groq_model,
        gemini_api_key=gem_key,
        gemini_model=gemini_model,
    )
    result = run_fn(fallback_choice)
    return result, fallback_choice

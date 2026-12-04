"""Tests for Gemini primary + Groq fallback LLM client."""

import pytest

from agents.serach_agent.llm_client import LLMChoice, build_llm, run_with_llm_fallback


def test_build_llm_requires_keys():
    with pytest.raises(ValueError, match="GROQ_API_KEY"):
        build_llm("groq", groq_api_key="")
    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        build_llm("gemini", gemini_api_key="")


def test_build_llm_groq_and_gemini_prefixes():
    groq_choice = build_llm("groq", groq_api_key="gsk_test", groq_model="llama-3.3-70b-versatile")
    assert groq_choice.provider == "groq"
    assert groq_choice.model_name == "groq/llama-3.3-70b-versatile"

    gemini_choice = build_llm("gemini", gemini_api_key="gem_test", gemini_model="gemini-3.5-flash-lite")
    assert gemini_choice.provider == "gemini"
    assert gemini_choice.model_name == "gemini/gemini-3.5-flash-lite"


def test_run_with_llm_fallback_uses_gemini_first():
    called_providers = []

    def fake_factory(provider, **_kwargs):
        return LLMChoice(provider=provider, model_name=f"{provider}/model", llm=object())

    def fake_run(choice: LLMChoice) -> str:
        called_providers.append(choice.provider)
        return "ok-from-gemini"

    result, used = run_with_llm_fallback(
        fake_run,
        groq_api_key="gsk_test",
        gemini_api_key="gem_test",
        fallback_enabled=True,
        llm_factory=fake_factory,
    )
    assert result == "ok-from-gemini"
    assert used.provider == "gemini"
    assert called_providers == ["gemini"]


def test_run_with_llm_fallback_switches_to_groq_on_gemini_error():
    called_providers = []

    def fake_factory(provider, **_kwargs):
        return LLMChoice(provider=provider, model_name=f"{provider}/model", llm=object())

    def fake_run(choice: LLMChoice) -> str:
        called_providers.append(choice.provider)
        if choice.provider == "gemini":
            raise RuntimeError("503 UNAVAILABLE")
        return "ok-from-groq"

    result, used = run_with_llm_fallback(
        fake_run,
        groq_api_key="gsk_test",
        gemini_api_key="gem_test",
        fallback_enabled=True,
        llm_factory=fake_factory,
    )
    assert result == "ok-from-groq"
    assert used.provider == "groq"
    assert called_providers == ["gemini", "groq"]


def test_run_with_llm_fallback_uses_groq_when_gemini_key_missing():
    called_providers = []

    def fake_factory(provider, **_kwargs):
        return LLMChoice(provider=provider, model_name=f"{provider}/model", llm=object())

    def fake_run(choice: LLMChoice) -> str:
        called_providers.append(choice.provider)
        return "ok-from-groq-direct"

    result, used = run_with_llm_fallback(
        fake_run,
        groq_api_key="gsk_test",
        gemini_api_key="",
        fallback_enabled=True,
        llm_factory=fake_factory,
    )
    assert result == "ok-from-groq-direct"
    assert used.provider == "groq"
    assert called_providers == ["groq"]


def test_run_with_llm_fallback_raises_when_no_keys():
    with pytest.raises(ValueError, match="No LLM API key available"):
        run_with_llm_fallback(
            lambda _choice: "x",
            groq_api_key="",
            gemini_api_key="",
            fallback_enabled=True,
        )

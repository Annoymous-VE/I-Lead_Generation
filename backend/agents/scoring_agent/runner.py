"""CLI entrypoint and pipeline orchestrator for the V7 Scoring Agent."""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

# Disable CrewAI telemetry/OTEL before importing CrewAI internals
os.environ.setdefault("CREWAI_DISABLE_TELEMETRY", "true")
os.environ.setdefault("OTEL_SDK_DISABLED", "true")

from agents.scoring_agent.agent import build_scoring_agent_crew
from agents.scoring_agent.config import (
    IST_TIMEZONE,
    LOGS_DIR,
    OUTPUT_DIR,
    SCORING_ENRICH_ENABLED,
    SCORING_INPUT_FILE,
)
from agents.scoring_agent.enricher import enrich_candidate
from agents.scoring_agent.rules import combine_lead_score, evaluate_eligibility_gates
from agents.scoring_agent.schema import (
    load_candidates_payload,
    normalize_input_candidate,
    parse_llm_score_response,
)
from pipeline.config import PIPELINE_LLM_CONCURRENCY
from pipeline.llm_runner import RateLimitedLLMRunner


def setup_logger(logs_dir: Path, timestamp: str) -> logging.Logger:
    """Configure console + file logging for a scoring run."""
    logs_dir.mkdir(parents=True, exist_ok=True)
    log_path = logs_dir / f"scoring_run_{timestamp}.log"

    run_logger = logging.getLogger("ve_scoring_agent")
    run_logger.setLevel(logging.INFO)
    run_logger.handlers.clear()

    formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")

    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setFormatter(formatter)
    run_logger.addHandler(file_handler)

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    run_logger.addHandler(stream_handler)

    # Route package logs (including llm_client fallback warnings) to the same outputs
    for pkg_name in ("agents.scoring_agent", "agents.serach_agent.llm_client"):
        pkg_logger = logging.getLogger(pkg_name)
        pkg_logger.setLevel(logging.INFO)
        pkg_logger.handlers.clear()
        pkg_logger.addHandler(file_handler)
        pkg_logger.addHandler(stream_handler)

    return run_logger


_SHARED_LLM_RUNNER: RateLimitedLLMRunner | None = None


def _default_llm_runner(run_fn: Callable[[Any], str]) -> tuple[str, Any]:
    """Use shared rate-limited Gemini-primary / Groq-fallback runner."""
    global _SHARED_LLM_RUNNER
    if _SHARED_LLM_RUNNER is None:
        _SHARED_LLM_RUNNER = RateLimitedLLMRunner()
    return _SHARED_LLM_RUNNER(run_fn)


def score_single_candidate(
    candidate: dict[str, Any],
    scored_at: str = "",
    enrich: bool = SCORING_ENRICH_ENABLED,
    enrich_fn: Callable[..., dict[str, Any]] = enrich_candidate,
    crew_builder: Callable[..., Any] = build_scoring_agent_crew,
    llm_runner: Callable[[Callable[[Any], str]], tuple[str, Any]] | None = None,
) -> tuple[dict[str, Any], str, str, str]:
    """Enrich and score a single candidate lead under V7 rules.

    Returns (scored_lead, raw_llm_output, used_provider, used_model).
    """
    logger = logging.getLogger("ve_scoring_agent")
    company = candidate.get("company_name") or candidate.get("source_url") or "Unknown"

    # Fast-path deterministic pre-gate check before spending web/LLM calls
    pre_gates = evaluate_eligibility_gates(candidate)
    if pre_gates:
        logger.info("Skipping enrichment/LLM for '%s' (pre-gate: %s)", company, "; ".join(pre_gates))
        scored = combine_lead_score(
            candidate,
            {"D1": 0, "D3": 0, "D5": 0, "Reason": "Skipped LLM due to deterministic pre-gate failure."},
            scored_at=scored_at,
        )
        return scored, "", "none", "none"

    enriched = enrich_fn(candidate, enabled=enrich)

    # Re-check deterministic gates after enrichment (e.g., if employee count > 500 was found)
    post_enrich_gates = evaluate_eligibility_gates(enriched)
    if post_enrich_gates:
        logger.info(
            "Skipping LLM for '%s' after enrichment (gate: %s)",
            company,
            "; ".join(post_enrich_gates),
        )
        scored = combine_lead_score(
            enriched,
            {"D1": 0, "D3": 0, "D5": 0, "Reason": "Skipped LLM after enrichment gate failure."},
            scored_at=scored_at,
        )
        return scored, "", "none", "none"

    active_runner = llm_runner or _default_llm_runner

    def _kickoff_with_choice(choice: Any) -> str:
        logger.info(
            "Scoring '%s' with provider=%s model=%s",
            company,
            getattr(choice, "provider", "unknown"),
            getattr(choice, "model_name", "unknown"),
        )
        crew = crew_builder(candidate=enriched, llm=choice.llm)
        return str(crew.kickoff())

    raw_output, used_choice = active_runner(_kickoff_with_choice)
    llm_scores = parse_llm_score_response(raw_output)
    scored = combine_lead_score(enriched, llm_scores, scored_at=scored_at)

    used_provider = getattr(used_choice, "provider", "unknown")
    used_model = getattr(used_choice, "model_name", "unknown")
    return scored, raw_output, used_provider, used_model


def _sort_key(lead: dict[str, Any]) -> tuple[int, int]:
    """Sort KEEP first, then HOLD, then REJECT, highest total_score first."""
    decision_rank = {"KEEP": 0, "HOLD": 1, "REJECT": 2}.get(
        str(lead.get("decision") or "REJECT"), 3
    )
    return (decision_rank, -int(lead.get("total_score") or 0))


def run_scoring_pipeline(
    input_path: Path | None = None,
    output_dir: Path | None = None,
    logs_dir: Path | None = None,
    enrich: bool = SCORING_ENRICH_ENABLED,
    limit: int | None = None,
    enrich_fn: Callable[..., dict[str, Any]] = enrich_candidate,
    crew_builder: Callable[..., Any] = build_scoring_agent_crew,
    llm_runner: Callable[[Callable[[Any], str]], tuple[str, Any]] | None = None,
    candidates_override: list[dict[str, Any]] | None = None,
    search_meta_override: dict[str, Any] | None = None,
    max_workers: int = PIPELINE_LLM_CONCURRENCY,
) -> dict[str, Any]:
    """Load candidate leads, enrich & score each concurrently via V7, and persist JSON + logs."""
    source_path = input_path or SCORING_INPUT_FILE
    target_dir = output_dir or OUTPUT_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    target_logs_dir = logs_dir or (LOGS_DIR if output_dir is None else target_dir / "logs")

    now_ist = datetime.now(IST_TIMEZONE)
    timestamp = now_ist.strftime("%Y%m%d_%H%M%S")
    scored_at = now_ist.isoformat()

    logger = setup_logger(target_logs_dir, timestamp)
    logger.info("Starting V7 Scoring Agent (input=%s, enrich=%s)", source_path, enrich)

    if candidates_override is not None:
        input_meta = dict(search_meta_override or {})
        candidates = [normalize_input_candidate(item) for item in candidates_override if isinstance(item, dict)]
    else:
        input_meta, candidates = load_candidates_payload(source_path)

    if limit is not None and limit >= 0:
        candidates = candidates[:limit]

    logger.info("Loaded %d candidate(s) to score", len(candidates))

    active_runner = llm_runner or _default_llm_runner
    scored_results: dict[int, tuple[dict[str, Any], str, str, str, str]] = {}

    def _score_one(idx: int, candidate: dict[str, Any]) -> tuple[int, dict[str, Any], str, str, str, str]:
        company = candidate.get("company_name") or candidate.get("source_url") or f"Lead #{idx}"
        logger.info("Processing lead %d/%d: %s", idx, len(candidates), company)
        scored, raw_output, provider, model = score_single_candidate(
            candidate,
            scored_at=scored_at,
            enrich=enrich,
            enrich_fn=enrich_fn,
            crew_builder=crew_builder,
            llm_runner=active_runner,
        )
        logger.info(
            "Scored '%s' -> total=%d decision=%s priority=%s",
            company,
            scored["total_score"],
            scored["decision"],
            scored["priority"],
        )
        return idx, scored, raw_output, provider, model, company

    if candidates:
        workers = max(1, min(max_workers, len(candidates)))
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = [
                executor.submit(_score_one, idx, cand)
                for idx, cand in enumerate(candidates, start=1)
            ]
            for future in as_completed(futures):
                idx, scored, raw_output, provider, model, company = future.result()
                scored_results[idx] = (scored, raw_output, provider, model, company)

    scored_leads: list[dict[str, Any]] = []
    raw_logs: list[str] = []
    providers_used: set[str] = set()

    for idx in sorted(scored_results):
        scored, raw_output, provider, model, company = scored_results[idx]
        scored_leads.append(scored)
        if provider != "none":
            providers_used.add(f"{provider}:{model}")
        raw_logs.append(f"=== Lead #{idx}: {company} ({provider}/{model}) ===\n{raw_output}\n")

    scored_leads.sort(key=_sort_key)

    (target_logs_dir / "last_scoring_raw.txt").write_text("\n".join(raw_logs), encoding="utf-8")

    keep_high_count = sum(
        1 for x in scored_leads if x["decision"] == "KEEP" and x["priority"] == "HIGH"
    )
    keep_medium_count = sum(
        1 for x in scored_leads if x["decision"] == "KEEP" and x["priority"] == "MEDIUM"
    )
    hold_count = sum(1 for x in scored_leads if x["decision"] == "HOLD")
    reject_count = sum(1 for x in scored_leads if x["decision"] == "REJECT")

    payload = {
        "run_at_ist": scored_at,
        "input_file": str(source_path),
        "search_run_at_ist": input_meta.get("run_at_ist", ""),
        "enrich_enabled": enrich,
        "llm_models_used": sorted(providers_used),
        "input_count": len(candidates),
        "scored_count": len(scored_leads),
        "keep_high_count": keep_high_count,
        "keep_medium_count": keep_medium_count,
        "hold_count": hold_count,
        "reject_count": reject_count,
        "scored_leads": scored_leads,
    }

    timestamped_path = target_dir / f"scored_leads_{timestamp}.json"
    latest_path = target_dir / "latest_scored_leads.json"
    serialized = json.dumps(payload, indent=2, ensure_ascii=False)
    timestamped_path.write_text(serialized, encoding="utf-8")
    latest_path.write_text(serialized, encoding="utf-8")

    logger.info(
        "=== SCORING DONE === total=%d KEEP_HIGH=%d KEEP_MEDIUM=%d HOLD=%d REJECT=%d saved=%s",
        len(scored_leads),
        keep_high_count,
        keep_medium_count,
        hold_count,
        reject_count,
        latest_path,
    )
    return payload


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the V7 Scoring Agent."""
    parser = argparse.ArgumentParser(description="Run the VE V7 Scoring Agent (Lead Qualifier).")
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help=f"Path to candidates JSON (default: {SCORING_INPUT_FILE}).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help=f"Override output directory (default: {OUTPUT_DIR}).",
    )
    parser.add_argument(
        "--logs-dir",
        type=Path,
        default=None,
        help=f"Override logs directory (default: {LOGS_DIR}).",
    )
    parser.add_argument(
        "--no-enrich",
        action="store_true",
        help="Disable live public-web enrichment for fast/offline scoring runs.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Maximum number of candidate leads to score in this run.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint returning 0 on success and 1 on failure."""
    args = parse_args(argv)
    try:
        run_scoring_pipeline(
            input_path=args.input,
            output_dir=args.output_dir,
            logs_dir=args.logs_dir,
            enrich=not args.no_enrich,
            limit=args.limit,
        )
        return 0
    except Exception as exc:
        logging.getLogger("ve_scoring_agent").exception("Scoring Agent failed: %s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())

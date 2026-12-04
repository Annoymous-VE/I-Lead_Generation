"""Master orchestrator chaining Search -> Scoring -> Verification -> Outreach."""

from __future__ import annotations

import json
import logging
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

# Disable CrewAI telemetry/OTEL before importing CrewAI internals
os.environ.setdefault("CREWAI_DISABLE_TELEMETRY", "true")
os.environ.setdefault("OTEL_SDK_DISABLED", "true")

from agents.outreach_agent.runner import run_outreach_pipeline
from agents.scoring_agent.runner import _sort_key, run_scoring_pipeline
from agents.serach_agent.config import BACKUP_ATS_QUERIES, get_queries_for_weekday
from agents.serach_agent.runner import run_search_pipeline
from agents.serach_agent.schema import normalize_url
from pipeline.config import (
    IST_TIMEZONE,
    LOGS_DIR,
    OUTPUT_DIR,
    PIPELINE_LLM_CONCURRENCY,
    PIPELINE_MAX_SEARCH_ROUNDS,
    PIPELINE_TARGET_KEEP_LEADS,
)
from pipeline.http_pool import get_shared_http_pool, reset_shared_http_pool
from pipeline.llm_runner import RateLimitedLLMRunner
from pipeline.verifier import verify_scored_leads

STAGES_ORDER = ("search", "scoring", "outreach")


def setup_pipeline_logger(logs_dir: Path, timestamp: str) -> logging.Logger:
    """Configure console + file logging for the master pipeline run."""
    logs_dir.mkdir(parents=True, exist_ok=True)
    log_path = logs_dir / f"pipeline_run_{timestamp}.log"

    run_logger = logging.getLogger("ve_pipeline")
    run_logger.setLevel(logging.INFO)
    run_logger.handlers.clear()

    formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")

    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setFormatter(formatter)
    run_logger.addHandler(file_handler)

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    run_logger.addHandler(stream_handler)

    return run_logger


def _count_verified_keep(leads: list[dict[str, Any]]) -> int:
    """Count KEEP (HIGH/MEDIUM) leads that passed deterministic verification."""
    return sum(
        1
        for lead in leads
        if str(lead.get("decision") or "").upper() == "KEEP"
        and str(lead.get("priority") or "").upper() in {"HIGH", "MEDIUM"}
        and str(lead.get("verification_status") or "VERIFIED") in {"VERIFIED", "PARTIAL"}
    )


def _merge_unique_by_url(existing: list[dict[str, Any]], incoming: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Merge lead/candidate lists while deduplicating by normalized source_url."""
    merged: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in existing + incoming:
        url = normalize_url(str(item.get("source_url") or ""))
        if url:
            if url in seen:
                continue
            seen.add(url)
        merged.append(item)
    return merged


def run_full_pipeline(
    weekday: int | None = None,
    output_dir: Path | None = None,
    logs_dir: Path | None = None,
    target_leads: int = PIPELINE_TARGET_KEEP_LEADS,
    max_rounds: int = PIPELINE_MAX_SEARCH_ROUNDS,
    from_stage: str = "search",
    to_stage: str = "outreach",
    enrich: bool = True,
    skip_dedup: bool = False,
    include_hold: bool = False,
    limit: int | None = None,
    concurrency: int = PIPELINE_LLM_CONCURRENCY,
    search_fn: Callable[..., dict[str, Any]] = run_search_pipeline,
    scoring_fn: Callable[..., dict[str, Any]] = run_scoring_pipeline,
    verify_fn: Callable[..., list[dict[str, Any]]] = verify_scored_leads,
    outreach_fn: Callable[..., dict[str, Any]] = run_outreach_pipeline,
    llm_runner: Any | None = None,
) -> dict[str, Any]:
    """Execute Search -> Scoring -> Verification -> Outreach with yield backfill."""
    if from_stage not in STAGES_ORDER or to_stage not in STAGES_ORDER:
        raise ValueError(f"Stages must be one of {STAGES_ORDER}")
    start_idx = STAGES_ORDER.index(from_stage)
    end_idx = STAGES_ORDER.index(to_stage)
    if start_idx > end_idx:
        raise ValueError(f"from_stage ({from_stage}) cannot come after to_stage ({to_stage})")

    target_dir = output_dir or OUTPUT_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    target_logs_dir = logs_dir or (LOGS_DIR if output_dir is None else target_dir / "logs")

    now_ist = datetime.now(IST_TIMEZONE)
    timestamp = now_ist.strftime("%Y%m%d_%H%M%S")
    active_weekday = weekday if weekday is not None else now_ist.weekday()

    logger = setup_pipeline_logger(target_logs_dir, timestamp)
    logger.info(
        "=== PIPELINE START === stages=%s->%s target_keep=%d max_rounds=%d concurrency=%d",
        from_stage,
        to_stage,
        target_leads,
        max_rounds,
        concurrency,
    )

    pipeline_started = time.monotonic()
    shared_llm = llm_runner or RateLimitedLLMRunner(max_concurrency=concurrency)
    stage_timings: dict[str, float] = {}

    all_candidates: list[dict[str, Any]] = []
    all_scored: list[dict[str, Any]] = []
    search_rounds_executed = 0
    search_meta: dict[str, Any] = {}
    scoring_meta: dict[str, Any] = {}
    outreach_payload: dict[str, Any] = {}

    try:
        run_search = start_idx <= 0 <= end_idx
        run_scoring = start_idx <= 1 <= end_idx
        run_outreach = start_idx <= 2 <= end_idx

        if run_search:
            t_search = time.monotonic()
            round_queries_list: list[list[str]] = [get_queries_for_weekday(active_weekday)]
            if max_rounds > 1:
                round_queries_list.append(list(BACKUP_ATS_QUERIES))
            for extra in range(2, max_rounds):
                round_queries_list.append(get_queries_for_weekday((active_weekday + extra) % 5))

            for round_num, queries in enumerate(round_queries_list[: max(1, max_rounds)], start=1):
                search_rounds_executed = round_num
                logger.info("Search Round %d/%d (%d queries)", round_num, max_rounds, len(queries))
                search_payload = search_fn(
                    weekday=active_weekday,
                    output_dir=target_dir,
                    logs_dir=target_logs_dir,
                    skip_dedup=skip_dedup,
                    queries_override=queries,
                    llm_runner=shared_llm,
                )
                search_meta = {k: v for k, v in search_payload.items() if k != "candidates"}
                round_candidates = list(search_payload.get("candidates") or [])
                all_candidates = _merge_unique_by_url(all_candidates, round_candidates)

                if not run_scoring:
                    break

                if round_candidates:
                    t_score = time.monotonic()
                    round_scoring = scoring_fn(
                        output_dir=target_dir,
                        logs_dir=target_logs_dir,
                        enrich=enrich,
                        limit=limit,
                        llm_runner=shared_llm,
                        candidates_override=round_candidates,
                        search_meta_override=search_meta,
                        max_workers=concurrency,
                    )
                    stage_timings["scoring_sec"] = round(
                        stage_timings.get("scoring_sec", 0.0) + (time.monotonic() - t_score), 2
                    )
                    scoring_meta = {k: v for k, v in round_scoring.items() if k != "scored_leads"}
                    verified_batch = verify_fn(list(round_scoring.get("scored_leads") or []))
                    all_scored = _merge_unique_by_url(all_scored, verified_batch)

                verified_keep = _count_verified_keep(all_scored)
                logger.info(
                    "After Round %d: candidates=%d scored=%d verified_keep=%d (target=%d)",
                    round_num,
                    len(all_candidates),
                    len(all_scored),
                    verified_keep,
                    target_leads,
                )
                if verified_keep >= target_leads:
                    break

            stage_timings["search_and_backfill_sec"] = round(time.monotonic() - t_search, 2)

            # Persist merged multi-round snapshots so latest_*.json reflect all rounds
            if search_rounds_executed > 1:
                merged_cand_payload = {
                    **search_meta,
                    "new_count": len(all_candidates),
                    "candidates": all_candidates,
                }
                (target_dir / "latest_candidates.json").write_text(
                    json.dumps(merged_cand_payload, indent=2, ensure_ascii=False),
                    encoding="utf-8",
                )
            if run_scoring and all_scored:
                all_scored.sort(key=_sort_key)
                merged_scored_payload = {
                    **scoring_meta,
                    "input_count": len(all_candidates),
                    "scored_count": len(all_scored),
                    "keep_high_count": sum(
                        1 for x in all_scored if x.get("decision") == "KEEP" and x.get("priority") == "HIGH"
                    ),
                    "keep_medium_count": sum(
                        1 for x in all_scored if x.get("decision") == "KEEP" and x.get("priority") == "MEDIUM"
                    ),
                    "hold_count": sum(1 for x in all_scored if x.get("decision") == "HOLD"),
                    "reject_count": sum(1 for x in all_scored if x.get("decision") == "REJECT"),
                    "scored_leads": all_scored,
                }
                (target_dir / "latest_scored_leads.json").write_text(
                    json.dumps(merged_scored_payload, indent=2, ensure_ascii=False),
                    encoding="utf-8",
                )

        elif run_scoring:
            # Resuming from scoring stage using existing latest_candidates.json
            t_score = time.monotonic()
            scoring_payload = scoring_fn(
                input_path=target_dir / "latest_candidates.json",
                output_dir=target_dir,
                logs_dir=target_logs_dir,
                enrich=enrich,
                limit=limit,
                llm_runner=shared_llm,
                max_workers=concurrency,
            )
            scoring_meta = {k: v for k, v in scoring_payload.items() if k != "scored_leads"}
            all_scored = verify_fn(list(scoring_payload.get("scored_leads") or []))
            all_scored.sort(key=_sort_key)
            stage_timings["scoring_sec"] = round(time.monotonic() - t_score, 2)

        if run_outreach:
            t_out = time.monotonic()
            # Pass in-memory verified leads when scoring ran in this invocation
            leads_for_outreach = all_scored if run_scoring else None
            if leads_for_outreach is not None:
                # Filter out UNVERIFIED leads from KEEP before outreach
                filtered_leads: list[dict[str, Any]] = []
                for lead in leads_for_outreach:
                    if (
                        str(lead.get("decision") or "").upper() == "KEEP"
                        and lead.get("verification_status") == "UNVERIFIED"
                    ):
                        downgraded = dict(lead)
                        downgraded["decision"] = "HOLD"
                        downgraded["priority"] = "MONITOR"
                        downgraded["reason"] = (
                            f"Downgraded by verifier (UNVERIFIED). {downgraded.get('reason', '')}"
                        ).strip()
                        filtered_leads.append(downgraded)
                    else:
                        filtered_leads.append(lead)
                leads_for_outreach = filtered_leads

            outreach_payload = outreach_fn(
                input_path=target_dir / "latest_scored_leads.json",
                output_dir=target_dir,
                logs_dir=target_logs_dir,
                limit=limit,
                skip_dedup=skip_dedup,
                include_hold=include_hold,
                llm_runner=shared_llm,
                scored_leads_override=leads_for_outreach,
                scoring_meta_override=scoring_meta,
                max_workers=concurrency,
            )
            stage_timings["outreach_sec"] = round(time.monotonic() - t_out, 2)

        total_sec = round(time.monotonic() - pipeline_started, 2)
        llm_metrics = getattr(shared_llm, "metrics", {})
        http_stats = get_shared_http_pool().stats

        manifest = {
            "run_at_ist": now_ist.isoformat(),
            "from_stage": from_stage,
            "to_stage": to_stage,
            "weekday": active_weekday,
            "target_leads": target_leads,
            "search_rounds_executed": search_rounds_executed,
            "candidates_count": len(all_candidates),
            "scored_count": len(all_scored),
            "verified_keep_count": _count_verified_keep(all_scored),
            "outreach_drafted_count": outreach_payload.get("drafted_count", 0),
            "timings_sec": {**stage_timings, "total_sec": total_sec},
            "llm_metrics": llm_metrics,
            "http_cache_stats": http_stats,
        }

        manifest_text = json.dumps(manifest, indent=2, ensure_ascii=False)
        (target_dir / f"pipeline_manifest_{timestamp}.json").write_text(manifest_text, encoding="utf-8")
        (target_dir / "latest_pipeline_manifest.json").write_text(manifest_text, encoding="utf-8")

        logger.info(
            "=== PIPELINE DONE === total=%.2fs rounds=%d candidates=%d verified_keep=%d drafted=%d",
            total_sec,
            search_rounds_executed,
            len(all_candidates),
            manifest["verified_keep_count"],
            manifest["outreach_drafted_count"],
        )
        return manifest
    finally:
        reset_shared_http_pool()

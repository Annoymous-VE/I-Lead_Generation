"""CLI entrypoint and pipeline orchestrator for the V7 Outreach Agent (Message Drafter)."""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Callable

# Disable CrewAI telemetry/OTEL before importing CrewAI internals
os.environ.setdefault("CREWAI_DISABLE_TELEMETRY", "true")
os.environ.setdefault("OTEL_SDK_DISABLED", "true")

from agents.outreach_agent.agent import build_outreach_agent_crew
from agents.outreach_agent.config import (
    IST_TIMEZONE,
    LOGS_DIR,
    OUTREACH_INPUT_FILE,
    OUTREACH_MAX_LEADS_PER_RUN,
    OUTPUT_DIR,
)
from agents.outreach_agent.rules import (
    assemble_outreach_record,
    build_verified_signal_summary,
    is_outreach_eligible,
    sanitize_and_validate_draft,
    select_recommended_channel,
)
from agents.outreach_agent.schema import (
    REVIEW_SHEET_COLUMNS,
    load_scored_leads_payload,
    normalize_scored_lead,
    parse_llm_outreach_response,
)
from agents.serach_agent.schema import normalize_url
from pipeline.config import PIPELINE_DOMAIN_COOLDOWN_DAYS, PIPELINE_LLM_CONCURRENCY
from pipeline.http_pool import extract_domain
from pipeline.llm_runner import RateLimitedLLMRunner


def setup_logger(logs_dir: Path, timestamp: str) -> logging.Logger:
    """Configure console + file logging for an outreach run."""
    logs_dir.mkdir(parents=True, exist_ok=True)
    log_path = logs_dir / f"outreach_run_{timestamp}.log"

    run_logger = logging.getLogger("ve_outreach_agent")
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
    for pkg_name in ("agents.outreach_agent", "agents.serach_agent.llm_client"):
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


def load_seen_outreach_domains(
    seen_domains_file: Path,
    now_ist: datetime,
    cooldown_days: int = PIPELINE_DOMAIN_COOLDOWN_DAYS,
) -> dict[str, str]:
    """Load recently drafted company domains still within the cooldown window."""
    if not seen_domains_file.exists():
        return {}
    try:
        raw = json.loads(seen_domains_file.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}
    if not isinstance(raw, dict):
        return {}

    cutoff = now_ist - timedelta(days=max(0, cooldown_days))
    active: dict[str, str] = {}
    for domain, ts_str in raw.items():
        try:
            dt = datetime.fromisoformat(str(ts_str))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=IST_TIMEZONE)
            if dt >= cutoff:
                active[str(domain).lower()] = str(ts_str)
        except ValueError:
            continue
    return active


def save_seen_outreach_domains(seen_domains_file: Path, domains_map: dict[str, str]) -> None:
    """Persist company domain cooldown timestamps."""
    seen_domains_file.parent.mkdir(parents=True, exist_ok=True)
    seen_domains_file.write_text(
        json.dumps(domains_map, indent=2, sort_keys=True),
        encoding="utf-8",
    )


def load_seen_outreach_urls(seen_file: Path) -> set[str]:
    """Load previously drafted source URLs from seen_outreach_urls.txt."""
    if not seen_file.exists():
        return set()
    lines = seen_file.read_text(encoding="utf-8").splitlines()
    return {normalize_url(line) for line in lines if line.strip()}


def save_seen_outreach_urls(seen_file: Path, seen_urls: set[str]) -> None:
    """Persist deduplicated drafted source URLs to seen_outreach_urls.txt."""
    seen_file.parent.mkdir(parents=True, exist_ok=True)
    sorted_urls = sorted(u for u in seen_urls if u)
    content = "\n".join(sorted_urls) + ("\n" if sorted_urls else "")
    seen_file.write_text(content, encoding="utf-8")


def draft_single_lead(
    lead: dict[str, Any],
    drafted_at: str = "",
    crew_builder: Callable[..., Any] = build_outreach_agent_crew,
    llm_runner: Callable[[Callable[[Any], str]], tuple[str, Any]] | None = None,
) -> tuple[dict[str, Any], str, str, str]:
    """Generate and validate a V7 outreach draft package for one qualified lead.

    Returns (outreach_record, raw_llm_output, used_provider, used_model).
    """
    logger = logging.getLogger("ve_outreach_agent")
    company = lead.get("company_name") or lead.get("source_url") or "Unknown"
    active_runner = llm_runner or _default_llm_runner

    def _kickoff_with_choice(choice: Any) -> str:
        logger.info(
            "Drafting outreach for '%s' with provider=%s model=%s",
            company,
            getattr(choice, "provider", "unknown"),
            getattr(choice, "model_name", "unknown"),
        )
        crew = crew_builder(lead=lead, llm=choice.llm)
        return str(crew.kickoff())

    raw_output, used_choice = active_runner(_kickoff_with_choice)
    parsed = parse_llm_outreach_response(raw_output)
    sanitized, warnings = sanitize_and_validate_draft(parsed, lead)
    record = assemble_outreach_record(
        lead,
        sanitized,
        warnings=warnings,
        drafted_at=drafted_at,
    )

    used_provider = getattr(used_choice, "provider", "unknown")
    used_model = getattr(used_choice, "model_name", "unknown")
    return record, raw_output, used_provider, used_model


def to_review_sheet_row(record: dict[str, Any], date_str: str) -> dict[str, str]:
    """Map an outreach record (or skipped lead) to V7 Review Sheet CSV columns."""
    decision = str(record.get("decision") or "").upper()
    priority = str(record.get("priority") or "").strip()
    tier = f"{decision} {priority}".strip() if priority and priority != "-" else decision

    signal = str(record.get("quoted_signal") or "").strip()
    if not signal:
        signal = build_verified_signal_summary(record)

    channel = str(record.get("recommended_channel") or "").strip()
    if not channel:
        channel = select_recommended_channel(record)

    return {
        "date": date_str,
        "tier": tier,
        "score": str(record.get("total_score", 0)),
        "d1_execution_signal": str(record.get("d1_execution_signal", 0)),
        "d2_hiring_intent": str(record.get("d2_hiring_intent", 0)),
        "d3_company_fit": str(record.get("d3_company_fit", 0)),
        "d4_remote_readiness": str(record.get("d4_remote_readiness", 0)),
        "d5_buying_trigger": str(record.get("d5_buying_trigger", 0)),
        "d6_repost_bonus": str(record.get("d6_repost_bonus", 0)),
        "d7_enrichment_confidence": str(record.get("d7_enrichment_confidence", 0)),
        "name": str(record.get("company_name") or ""),
        "country": str(record.get("country") or ""),
        "need": str(record.get("job_title") or ""),
        "signal": signal,
        "source_url": str(record.get("source_url") or ""),
        "email": str(record.get("email") or ""),
        "phone": str(record.get("phone") or ""),
        "linkedin": str(record.get("linkedin") or ""),
        "instagram": str(record.get("instagram") or ""),
        "channel": channel,
        "draft_subject": str(record.get("draft_subject") or ""),
        "draft_body": str(record.get("draft_body") or ""),
        "approve": str(record.get("approve") or ""),
        "status": str(record.get("status") or ""),
        "notes": str(record.get("notes") or ""),
    }


def write_review_csv(csv_path: Path, rows: list[dict[str, str]]) -> None:
    """Write review-sheet rows to CSV with UTF-8-SIG encoding for Excel compatibility."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=REVIEW_SHEET_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({col: row.get(col, "") for col in REVIEW_SHEET_COLUMNS})


def append_daily_leads_csv(csv_path: Path, new_rows: list[dict[str, str]]) -> None:
    """Append today's all-tier rows into daily_leads.csv, avoiding same-day URL duplicates."""
    existing_rows: list[dict[str, str]] = []
    seen_keys: set[tuple[str, str]] = set()

    if csv_path.exists():
        with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                clean_row = {col: str(row.get(col) or "") for col in REVIEW_SHEET_COLUMNS}
                existing_rows.append(clean_row)
                url = normalize_url(clean_row["source_url"])
                if url:
                    seen_keys.add((clean_row["date"], url))

    for row in new_rows:
        url = normalize_url(row.get("source_url", ""))
        key = (row.get("date", ""), url)
        if url and key in seen_keys:
            continue
        if url:
            seen_keys.add(key)
        existing_rows.append(row)

    write_review_csv(csv_path, existing_rows)


def _skipped_daily_row(lead: dict[str, Any], date_str: str, skip_reason: str) -> dict[str, str]:
    """Create a non-drafted summary row for daily_leads.csv (HOLD/REJECT/seen)."""
    decision = str(lead.get("decision") or "").upper()
    if decision == "HOLD":
        status = "HOLD_MONITOR"
    elif decision == "REJECT":
        status = "REJECTED"
    else:
        status = "SKIPPED"

    lead_copy = dict(lead)
    lead_copy["status"] = status
    lead_copy["notes"] = skip_reason or str(lead.get("reason") or "")
    lead_copy["approve"] = ""
    return to_review_sheet_row(lead_copy, date_str=date_str)


def run_outreach_pipeline(
    input_path: Path | None = None,
    output_dir: Path | None = None,
    logs_dir: Path | None = None,
    limit: int | None = None,
    skip_dedup: bool = False,
    include_hold: bool = False,
    crew_builder: Callable[..., Any] = build_outreach_agent_crew,
    llm_runner: Callable[[Callable[[Any], str]], tuple[str, Any]] | None = None,
    scored_leads_override: list[dict[str, Any]] | None = None,
    scoring_meta_override: dict[str, Any] | None = None,
    max_workers: int = PIPELINE_LLM_CONCURRENCY,
) -> dict[str, Any]:
    """Load scored leads, draft outreach concurrently for KEEP HIGH/MEDIUM, and persist JSON + CSV."""
    source_path = input_path or OUTREACH_INPUT_FILE
    target_dir = output_dir or OUTPUT_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    target_logs_dir = logs_dir or (LOGS_DIR if output_dir is None else target_dir / "logs")

    now_ist = datetime.now(IST_TIMEZONE)
    timestamp = now_ist.strftime("%Y%m%d_%H%M%S")
    drafted_at = now_ist.isoformat()
    date_str = now_ist.strftime("%Y-%m-%d")

    logger = setup_logger(target_logs_dir, timestamp)
    logger.info(
        "Starting V7 Outreach Agent (input=%s, include_hold=%s, skip_dedup=%s)",
        source_path,
        include_hold,
        skip_dedup,
    )

    if scored_leads_override is not None:
        input_meta = dict(scoring_meta_override or {})
        scored_leads = [normalize_scored_lead(item) for item in scored_leads_override if isinstance(item, dict)]
    else:
        input_meta, scored_leads = load_scored_leads_payload(source_path)

    logger.info("Loaded %d scored lead(s)", len(scored_leads))

    seen_file = target_dir / "seen_outreach_urls.txt"
    seen_domains_file = target_dir / "seen_outreach_domains.json"
    seen_urls = set() if skip_dedup else load_seen_outreach_urls(seen_file)
    updated_seen = set(seen_urls)
    seen_domains = {} if skip_dedup else load_seen_outreach_domains(seen_domains_file, now_ist)
    updated_domains = dict(seen_domains)

    effective_limit = limit if limit is not None else (OUTREACH_MAX_LEADS_PER_RUN or None)

    outreach_leads: list[dict[str, Any]] = []
    today_csv_rows: list[dict[str, str]] = []
    daily_csv_rows: list[dict[str, str]] = []
    raw_logs: list[str] = []
    providers_used: set[str] = set()

    eligible_count = 0
    skipped_ineligible_count = 0
    skipped_seen_count = 0
    to_draft: list[tuple[int, dict[str, Any], str, str, str]] = []

    for idx, lead in enumerate(scored_leads, start=1):
        company = lead.get("company_name") or lead.get("source_url") or f"Lead #{idx}"
        eligible, ineligible_reason = is_outreach_eligible(lead, include_hold=include_hold)
        if not eligible:
            skipped_ineligible_count += 1
            logger.info("Skipping '%s' (%s)", company, ineligible_reason)
            daily_csv_rows.append(_skipped_daily_row(lead, date_str=date_str, skip_reason=ineligible_reason))
            continue

        source_url = normalize_url(str(lead.get("source_url") or ""))
        domain = extract_domain(str(lead.get("company_website") or ""))
        if not skip_dedup and source_url and source_url in updated_seen:
            skipped_seen_count += 1
            logger.info("Skipping '%s' (already drafted URL: %s)", company, source_url)
            continue
        if not skip_dedup and domain and domain in updated_domains:
            skipped_seen_count += 1
            logger.info("Skipping '%s' (domain '%s' in cooldown)", company, domain)
            continue

        eligible_count += 1
        if effective_limit is not None and effective_limit >= 0 and len(to_draft) >= effective_limit:
            logger.info("Reached outreach draft limit (%d); recording '%s' as SKIPPED_LIMIT.", effective_limit, company)
            daily_csv_rows.append(_skipped_daily_row(lead, date_str=date_str, skip_reason="Outreach per-run limit reached"))
            continue

        # Reserve URL/domain in-batch so two roles at same company aren't both drafted in one run
        if not skip_dedup:
            if source_url:
                updated_seen.add(source_url)
            if domain:
                updated_domains[domain] = drafted_at
        to_draft.append((idx, lead, company, source_url, domain))

    active_runner = llm_runner or _default_llm_runner
    drafted_results: dict[int, tuple[dict[str, Any], str, str, str, str, str, str]] = {}

    if to_draft:
        workers = max(1, min(max_workers, len(to_draft)))

        def _draft_one(item: tuple[int, dict[str, Any], str, str, str]):
            idx, lead, company, source_url, domain = item
            record, raw_output, provider, model = draft_single_lead(
                lead,
                drafted_at=drafted_at,
                crew_builder=crew_builder,
                llm_runner=active_runner,
            )
            return idx, record, raw_output, provider, model, company, source_url, domain

        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = [executor.submit(_draft_one, item) for item in to_draft]
            for future in as_completed(futures):
                idx, record, raw_output, provider, model, company, source_url, domain = future.result()
                drafted_results[idx] = (record, raw_output, provider, model, company, source_url, domain)

    for idx in sorted(drafted_results):
        record, raw_output, provider, model, company, source_url, domain = drafted_results[idx]
        outreach_leads.append(record)
        row = to_review_sheet_row(record, date_str=date_str)
        today_csv_rows.append(row)
        daily_csv_rows.append(row)

        if provider != "none":
            providers_used.add(f"{provider}:{model}")
        if not skip_dedup and record["status"] == "DRAFT_FAILED":
            if source_url and source_url in updated_seen and source_url not in seen_urls:
                updated_seen.discard(source_url)
            if domain and domain in updated_domains and domain not in seen_domains:
                updated_domains.pop(domain, None)

        raw_logs.append(f"=== Lead #{idx}: {company} ({provider}/{model}) ===\n{raw_output}\n")
        logger.info(
            "Drafted '%s' -> channel=%s words=%d status=%s",
            company,
            record["recommended_channel"],
            record["draft_word_count"],
            record["status"],
        )

    (target_logs_dir / "last_outreach_raw.txt").write_text("\n".join(raw_logs), encoding="utf-8")

    if not skip_dedup:
        save_seen_outreach_urls(seen_file, updated_seen)
        save_seen_outreach_domains(seen_domains_file, updated_domains)

    today_csv_path = target_dir / "today_rows.csv"
    daily_csv_path = target_dir / "daily_leads.csv"
    write_review_csv(today_csv_path, today_csv_rows)
    append_daily_leads_csv(daily_csv_path, daily_csv_rows)

    payload = {
        "run_at_ist": drafted_at,
        "input_file": str(source_path),
        "scoring_run_at_ist": input_meta.get("run_at_ist", ""),
        "include_hold": include_hold,
        "llm_models_used": sorted(providers_used),
        "input_count": len(scored_leads),
        "eligible_count": eligible_count,
        "skipped_ineligible_count": skipped_ineligible_count,
        "skipped_seen_count": skipped_seen_count,
        "drafted_count": len(outreach_leads),
        "pending_approval_count": sum(
            1 for r in outreach_leads if r.get("status") == "PENDING_HUMAN_APPROVAL"
        ),
        "outreach_leads": outreach_leads,
    }

    timestamped_path = target_dir / f"outreach_leads_{timestamp}.json"
    latest_path = target_dir / "latest_outreach.json"
    serialized = json.dumps(payload, indent=2, ensure_ascii=False)
    timestamped_path.write_text(serialized, encoding="utf-8")
    latest_path.write_text(serialized, encoding="utf-8")

    logger.info(
        "=== OUTREACH DONE === input=%d eligible=%d drafted=%d skipped_tier=%d skipped_seen=%d saved=%s",
        len(scored_leads),
        eligible_count,
        len(outreach_leads),
        skipped_ineligible_count,
        skipped_seen_count,
        latest_path,
    )
    return payload


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the V7 Outreach Agent."""
    parser = argparse.ArgumentParser(description="Run the VE V7 Outreach Agent (Message Drafter).")
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help=f"Path to scored leads JSON (default: {OUTREACH_INPUT_FILE}).",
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
        "--limit",
        type=int,
        default=None,
        help="Maximum number of eligible leads to draft in this run.",
    )
    parser.add_argument(
        "--skip-dedup",
        action="store_true",
        help="Skip seen_outreach_urls.txt filtering for repeated test runs.",
    )
    parser.add_argument(
        "--include-hold",
        action="store_true",
        help="Also generate drafts for HOLD/MONITOR leads (default: KEEP HIGH/MEDIUM only).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint returning 0 on success and 1 on failure."""
    args = parse_args(argv)
    try:
        run_outreach_pipeline(
            input_path=args.input,
            output_dir=args.output_dir,
            logs_dir=args.logs_dir,
            limit=args.limit,
            skip_dedup=args.skip_dedup,
            include_hold=args.include_hold,
        )
        return 0
    except Exception as exc:
        logging.getLogger("ve_outreach_agent").exception("Outreach Agent failed: %s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())

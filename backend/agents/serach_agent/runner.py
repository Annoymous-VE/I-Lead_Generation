"""CLI entrypoint for running the Search Agent with Gemini primary + Groq fallback."""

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

from agents.serach_agent.agent import build_search_agent_crew
from agents.serach_agent.config import (
    IST_TIMEZONE,
    LOGS_DIR,
    MAX_PAGES_TO_PREFETCH,
    OUTPUT_DIR,
    SEARCH_MAX_RESULTS,
    get_queries_for_weekday,
)
from agents.serach_agent.llm_client import LLMChoice
from agents.serach_agent.page_fetcher import format_prefetched_context, prefetch_hits
from agents.serach_agent.schema import normalize_url, parse_candidates
from agents.serach_agent.search_tool import run_daily_searches
from pipeline.config import PIPELINE_LLM_CONCURRENCY, PIPELINE_SEARCH_CHUNK_SIZE
from pipeline.llm_runner import RateLimitedLLMRunner


def setup_logger(logs_dir: Path, timestamp: str) -> logging.Logger:
    """Configure console + file logging for a search run."""
    logs_dir.mkdir(parents=True, exist_ok=True)
    log_path = logs_dir / f"search_run_{timestamp}.log"

    run_logger = logging.getLogger("ve_search_agent")
    run_logger.setLevel(logging.INFO)
    run_logger.handlers.clear()

    formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")

    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setFormatter(formatter)
    run_logger.addHandler(file_handler)

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    run_logger.addHandler(stream_handler)

    # Also route module-level logs (e.g. llm_client fallback warnings) to the same outputs
    pkg_logger = logging.getLogger("agents.serach_agent")
    pkg_logger.setLevel(logging.INFO)
    pkg_logger.handlers.clear()
    pkg_logger.addHandler(file_handler)
    pkg_logger.addHandler(stream_handler)

    return run_logger


def load_seen_urls(seen_file: Path) -> set[str]:
    """Load previously seen source URLs from seen_urls.txt."""
    if not seen_file.exists():
        return set()
    lines = seen_file.read_text(encoding="utf-8").splitlines()
    return {normalize_url(line) for line in lines if line.strip()}


def save_seen_urls(seen_file: Path, seen_urls: set[str]) -> None:
    """Persist deduplicated source URLs to seen_urls.txt."""
    seen_file.parent.mkdir(parents=True, exist_ok=True)
    sorted_urls = sorted(u for u in seen_urls if u)
    content = "\n".join(sorted_urls) + ("\n" if sorted_urls else "")
    seen_file.write_text(content, encoding="utf-8")


def filter_new_candidates(
    candidates: list[dict[str, Any]],
    seen_urls: set[str],
) -> tuple[list[dict[str, Any]], set[str]]:
    """Filter out candidates whose source_url is already in seen_urls."""
    updated_seen = set(seen_urls)
    new_candidates: list[dict[str, Any]] = []

    for item in candidates:
        url = normalize_url(str(item.get("source_url") or ""))
        if url and url in updated_seen:
            continue
        if url:
            updated_seen.add(url)
        new_candidates.append(item)

    return new_candidates, updated_seen


def _chunk_list(items: list[Any], chunk_size: int) -> list[list[Any]]:
    """Split items into non-empty slices of at most chunk_size."""
    size = max(1, chunk_size)
    return [items[i : i + size] for i in range(0, len(items), size)]


def _extract_candidates_in_chunks(
    enriched_hits: list[dict[str, Any]],
    queries: list[str],
    fetched_at: str,
    llm_runner: Callable[[Callable[[LLMChoice], str]], tuple[str, LLMChoice]],
    chunk_size: int = PIPELINE_SEARCH_CHUNK_SIZE,
    max_workers: int = PIPELINE_LLM_CONCURRENCY,
) -> tuple[list[dict[str, Any]], str, str, str]:
    """Run Search Agent LLM extraction concurrently across small hit chunks."""
    chunks = _chunk_list(enriched_hits, chunk_size)
    logger = logging.getLogger("ve_search_agent")
    logger.info("Extracting leads across %d chunk(s) (chunk_size=%d)", len(chunks), chunk_size)

    def _process_chunk(chunk_idx: int, chunk: list[dict[str, Any]]) -> tuple[int, str, LLMChoice]:
        context_text = format_prefetched_context(chunk)

        def _kickoff_with_choice(choice: LLMChoice) -> str:
            logger.info(
                "Chunk %d/%d running Search Agent with provider=%s model=%s",
                chunk_idx,
                len(chunks),
                choice.provider,
                choice.model_name,
            )
            crew = build_search_agent_crew(
                queries=queries,
                llm=choice.llm,
                pre_collected_context=context_text,
            )
            return str(crew.kickoff())

        raw, choice = llm_runner(_kickoff_with_choice)
        return chunk_idx, raw, choice

    chunk_outputs: dict[int, tuple[str, LLMChoice]] = {}
    workers = max(1, min(max_workers, len(chunks)))
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = [
            executor.submit(_process_chunk, idx, chunk)
            for idx, chunk in enumerate(chunks, start=1)
        ]
        for future in as_completed(futures):
            idx, raw, choice = future.result()
            chunk_outputs[idx] = (raw, choice)

    merged_candidates: list[dict[str, Any]] = []
    seen_batch_urls: set[str] = set()
    raw_sections: list[str] = []
    providers: list[str] = []
    models: list[str] = []

    for idx in sorted(chunk_outputs):
        raw, choice = chunk_outputs[idx]
        raw_sections.append(f"=== Chunk {idx}/{len(chunks)} ({choice.provider}/{choice.model_name}) ===\n{raw}")
        if choice.provider not in providers:
            providers.append(choice.provider)
        if choice.model_name not in models:
            models.append(choice.model_name)

        for cand in parse_candidates(raw, fetched_at=fetched_at):
            url = normalize_url(str(cand.get("source_url") or ""))
            if url:
                if url in seen_batch_urls:
                    continue
                seen_batch_urls.add(url)
            merged_candidates.append(cand)

    return (
        merged_candidates,
        "\n\n".join(raw_sections),
        ", ".join(providers) or "none",
        ", ".join(models) or "none",
    )


def run_search_pipeline(
    weekday: int | None = None,
    output_dir: Path | None = None,
    logs_dir: Path | None = None,
    skip_dedup: bool = False,
    max_results: int = SEARCH_MAX_RESULTS,
    max_pages_prefetch: int = MAX_PAGES_TO_PREFETCH,
    queries_override: list[str] | None = None,
    llm_runner: Callable[[Callable[[LLMChoice], str]], tuple[str, LLMChoice]] | None = None,
    chunk_size: int = PIPELINE_SEARCH_CHUNK_SIZE,
) -> dict[str, Any]:
    """Execute deterministic search + prefetch, then qualify/structure leads via LLM."""
    target_dir = output_dir or OUTPUT_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    target_logs_dir = logs_dir or (LOGS_DIR if output_dir is None else target_dir / "logs")

    now_ist = datetime.now(IST_TIMEZONE)
    timestamp = now_ist.strftime("%Y%m%d_%H%M%S")
    fetched_at = now_ist.isoformat()
    active_weekday = weekday if weekday is not None else now_ist.weekday()

    logger = setup_logger(target_logs_dir, timestamp)
    queries = list(queries_override) if queries_override is not None else get_queries_for_weekday(active_weekday)
    logger.info(
        "Starting V7 Search Agent (weekday=%s, queries=%d, max_results=%d)",
        active_weekday,
        len(queries),
        max_results,
    )

    seen_file = target_dir / "seen_urls.txt"
    seen_urls = set() if skip_dedup else load_seen_urls(seen_file)

    # Step 1: Run all daily queries in Python (saves LLM iterations & skips already-seen URLs)
    hits = run_daily_searches(
        queries=queries,
        max_results=max_results,
        seen_urls=seen_urls,
    )
    logger.info("Collected %d unique new search hits across %d queries", len(hits), len(queries))

    # Step 2: Pre-fetch public webpages concurrently for non-blocked hits
    enriched_hits = prefetch_hits(hits, max_pages=max_pages_prefetch)
    prefetched_ok = sum(1 for h in enriched_hits if h.get("page_info") and "text_excerpt" in h["page_info"])
    logger.info("Pre-fetched %d public webpages cleanly", prefetched_ok)

    if not enriched_hits:
        logger.warning("No usable search hits found; skipping LLM call.")
        raw_output = "[]"
        used_provider = "none"
        used_model = "none"
        parsed: list[dict[str, Any]] = []
    else:
        active_runner = llm_runner or RateLimitedLLMRunner()
        parsed, raw_output, used_provider, used_model = _extract_candidates_in_chunks(
            enriched_hits=enriched_hits,
            queries=queries,
            fetched_at=fetched_at,
            llm_runner=active_runner,
            chunk_size=chunk_size,
        )

    # Save raw output for debugging/auditing in logs_dir
    (target_logs_dir / "last_search_raw.txt").write_text(raw_output, encoding="utf-8")

    if skip_dedup:
        final_candidates = parsed
    else:
        final_candidates, updated_seen = filter_new_candidates(parsed, seen_urls)
        save_seen_urls(seen_file, updated_seen)

    payload = {
        "run_at_ist": fetched_at,
        "weekday": active_weekday,
        "llm_provider": used_provider,
        "llm_model": used_model,
        "search_hits_count": len(hits),
        "prefetched_count": prefetched_ok,
        "raw_count": len(parsed),
        "new_count": len(final_candidates),
        "candidates": final_candidates,
    }

    timestamped_path = target_dir / f"search_candidates_{timestamp}.json"
    latest_path = target_dir / "latest_candidates.json"
    serialized = json.dumps(payload, indent=2, ensure_ascii=False)
    timestamped_path.write_text(serialized, encoding="utf-8")
    latest_path.write_text(serialized, encoding="utf-8")

    logger.info(
        "=== SEARCH DONE === provider=%s model=%s hits=%d prefetched=%d parsed=%d new=%d saved=%s",
        used_provider,
        used_model,
        len(hits),
        prefetched_ok,
        len(parsed),
        len(final_candidates),
        latest_path,
    )
    return payload


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for manual runs and weekday query testing."""
    parser = argparse.ArgumentParser(description="Run the VE V7 Search Agent (Lead Finder).")
    parser.add_argument(
        "--weekday",
        type=int,
        choices=range(0, 7),
        default=None,
        help="Override weekday index (0=Mon .. 4=Fri) to test query rotation.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Override output directory (default: output/).",
    )
    parser.add_argument(
        "--logs-dir",
        type=Path,
        default=None,
        help="Override logs directory (default: logs/).",
    )
    parser.add_argument(
        "--skip-dedup",
        action="store_true",
        help="Skip seen_urls.txt filtering for repeated test runs.",
    )
    parser.add_argument(
        "--max-results",
        type=int,
        default=SEARCH_MAX_RESULTS,
        help=f"Maximum search results per query (default: {SEARCH_MAX_RESULTS}).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint returning 0 on success and 1 on failure."""
    args = parse_args(argv)
    try:
        run_search_pipeline(
            weekday=args.weekday,
            output_dir=args.output_dir,
            logs_dir=args.logs_dir,
            skip_dedup=args.skip_dedup,
            max_results=args.max_results,
        )
        return 0
    except Exception as exc:
        logging.getLogger("ve_search_agent").exception("Search Agent failed: %s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())

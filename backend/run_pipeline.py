"""Top-level CLI entrypoint for the end-to-end V7 Lead Generation Pipeline."""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

os.environ.setdefault("CREWAI_DISABLE_TELEMETRY", "true")
os.environ.setdefault("OTEL_SDK_DISABLED", "true")

from pipeline.config import (
    PIPELINE_LLM_CONCURRENCY,
    PIPELINE_MAX_SEARCH_ROUNDS,
    PIPELINE_TARGET_KEEP_LEADS,
)
from pipeline.orchestrator import STAGES_ORDER, run_full_pipeline


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the unified V7 pipeline."""
    parser = argparse.ArgumentParser(
        description="Run the end-to-end V7 Lead Generation Pipeline (Search -> Score -> Verify -> Outreach)."
    )
    parser.add_argument(
        "--target-leads",
        type=int,
        default=PIPELINE_TARGET_KEEP_LEADS,
        help=f"Target minimum verified KEEP leads per run (default: {PIPELINE_TARGET_KEEP_LEADS}).",
    )
    parser.add_argument(
        "--max-rounds",
        type=int,
        default=PIPELINE_MAX_SEARCH_ROUNDS,
        help=f"Maximum search rounds including ATS backfill (default: {PIPELINE_MAX_SEARCH_ROUNDS}).",
    )
    parser.add_argument(
        "--weekday",
        type=int,
        choices=range(0, 7),
        default=None,
        help="Override weekday index (0=Mon .. 4=Fri) for query rotation.",
    )
    parser.add_argument(
        "--from-stage",
        choices=STAGES_ORDER,
        default="search",
        help="Stage to start from (default: search).",
    )
    parser.add_argument(
        "--to-stage",
        choices=STAGES_ORDER,
        default="outreach",
        help="Stage to stop after (default: outreach).",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=PIPELINE_LLM_CONCURRENCY,
        help=f"Max concurrent LLM workers (default: {PIPELINE_LLM_CONCURRENCY}).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Override output directory (default: backend/output).",
    )
    parser.add_argument(
        "--logs-dir",
        type=Path,
        default=None,
        help="Override logs directory (default: backend/logs).",
    )
    parser.add_argument(
        "--no-enrich",
        action="store_true",
        help="Disable live public-web enrichment during scoring.",
    )
    parser.add_argument(
        "--include-hold",
        action="store_true",
        help="Also generate outreach drafts for HOLD/MONITOR leads.",
    )
    parser.add_argument(
        "--skip-dedup",
        action="store_true",
        help="Skip seen URL/domain deduplication for repeated test runs.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional cap on leads scored/drafted.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint returning 0 on success and 1 on failure."""
    args = parse_args(argv)
    try:
        run_full_pipeline(
            weekday=args.weekday,
            output_dir=args.output_dir,
            logs_dir=args.logs_dir,
            target_leads=args.target_leads,
            max_rounds=args.max_rounds,
            from_stage=args.from_stage,
            to_stage=args.to_stage,
            enrich=not args.no_enrich,
            skip_dedup=args.skip_dedup,
            include_hold=args.include_hold,
            limit=args.limit,
            concurrency=args.concurrency,
        )
        return 0
    except Exception as exc:
        logging.getLogger("ve_pipeline").exception("Pipeline failed: %s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())

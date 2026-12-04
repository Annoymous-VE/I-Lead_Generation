"""Unified configuration for the end-to-end V7 Lead Generation Pipeline."""

from __future__ import annotations

import os
from pathlib import Path
from zoneinfo import ZoneInfo

from dotenv import load_dotenv

# Resolve backend root (backend/pipeline/config.py -> backend/) and load .env
PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

OUTPUT_DIR = Path(os.getenv("OUTPUT_DIR", str(PROJECT_ROOT / "output")))
LOGS_DIR = Path(os.getenv("LOGS_DIR", str(PROJECT_ROOT / "logs")))
IST_TIMEZONE = ZoneInfo("Asia/Kolkata")

# Target yield & multi-round backfill settings
PIPELINE_TARGET_KEEP_LEADS = int(os.getenv("PIPELINE_TARGET_KEEP_LEADS", "5"))
PIPELINE_MAX_SEARCH_ROUNDS = int(os.getenv("PIPELINE_MAX_SEARCH_ROUNDS", "2"))

# Concurrency & rate-limit settings (tuned for free-tier Gemini/Groq + DDGS)
PIPELINE_HTTP_CONCURRENCY = int(os.getenv("PIPELINE_HTTP_CONCURRENCY", "8"))
PIPELINE_HTTP_TIMEOUT = float(os.getenv("PIPELINE_HTTP_TIMEOUT", "12.0"))

PIPELINE_SEARCH_CONCURRENCY = int(os.getenv("PIPELINE_SEARCH_CONCURRENCY", "3"))
PIPELINE_SEARCH_DELAY_SECONDS = float(os.getenv("PIPELINE_SEARCH_DELAY_SECONDS", "1.2"))

PIPELINE_LLM_CONCURRENCY = int(os.getenv("PIPELINE_LLM_CONCURRENCY", "3"))
PIPELINE_LLM_MAX_RPM = int(os.getenv("PIPELINE_LLM_MAX_RPM", "15"))
PIPELINE_LLM_MAX_RETRIES = int(os.getenv("PIPELINE_LLM_MAX_RETRIES", "2"))

# Search chunking & deduplication
PIPELINE_SEARCH_CHUNK_SIZE = int(os.getenv("PIPELINE_SEARCH_CHUNK_SIZE", "5"))
PIPELINE_DOMAIN_COOLDOWN_DAYS = int(os.getenv("PIPELINE_DOMAIN_COOLDOWN_DAYS", "14"))

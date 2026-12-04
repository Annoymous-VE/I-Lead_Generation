"""Configuration, eligibility defaults, brand links, and draft guardrails for Outreach Agent."""

from __future__ import annotations

import os
from pathlib import Path
from zoneinfo import ZoneInfo

from dotenv import load_dotenv

# Resolve backend root (backend/agents/outreach_agent/config.py -> backend/) and load .env
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
load_dotenv(PROJECT_ROOT / ".env")

# Output, Logs & Timezone (aligned with serach_agent and scoring_agent)
OUTPUT_DIR = Path(os.getenv("OUTPUT_DIR", str(PROJECT_ROOT / "output")))
LOGS_DIR = Path(os.getenv("LOGS_DIR", str(PROJECT_ROOT / "logs")))
IST_TIMEZONE = ZoneInfo("Asia/Kolkata")

# Default input produced by scoring_agent
OUTREACH_INPUT_FILE = Path(
    os.getenv("OUTREACH_INPUT_FILE", str(OUTPUT_DIR / "latest_scored_leads.json"))
)

# V7 Proposal & IT Setup Guide: Message Drafter runs for KEEP HIGH / MEDIUM leads only
OUTREACH_ELIGIBLE_DECISIONS: tuple[str, ...] = ("KEEP",)
OUTREACH_ELIGIBLE_PRIORITIES: tuple[str, ...] = ("HIGH", "MEDIUM")

# Optional cap per run (0 = no cap)
OUTREACH_MAX_LEADS_PER_RUN = int(os.getenv("OUTREACH_MAX_LEADS_PER_RUN", "0"))

# Draft length guidance (~90 words target for first-touch message)
OUTREACH_TARGET_WORD_MIN = int(os.getenv("OUTREACH_TARGET_WORD_MIN", "60"))
OUTREACH_TARGET_WORD_MAX = int(os.getenv("OUTREACH_TARGET_WORD_MAX", "120"))
OUTREACH_IDEAL_WORDS = int(os.getenv("OUTREACH_IDEAL_WORDS", "90"))
OUTREACH_DM_MAX_WORDS = int(os.getenv("OUTREACH_DM_MAX_WORDS", "60"))

# VE brand identity & allowed links (never include unapproved or competitor URLs)
VE_BRAND_NAME = os.getenv("VE_BRAND_NAME", "Virtual Employee").strip() or "Virtual Employee"
VE_WEBSITE_URL = (
    os.getenv("VE_WEBSITE_URL", "https://www.virtualemployee.com").strip()
    or "https://www.virtualemployee.com"
)
OUTREACH_ALLOWED_DOMAINS: tuple[str, ...] = ("virtualemployee.com",)

# Human-in-the-loop gate: the agent only drafts and never sends messages
OUTREACH_DEFAULT_STATUS = "PENDING_HUMAN_APPROVAL"

# Priority order for selecting the primary written outreach channel
CHANNEL_PRIORITY_ORDER: tuple[str, ...] = (
    "email",
    "linkedin",
    "phone",
    "instagram",
)

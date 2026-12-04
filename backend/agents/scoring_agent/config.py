"""Configuration, V7 scoring thresholds, role keywords, and eligibility gate rules."""

from __future__ import annotations

import os
from pathlib import Path
from zoneinfo import ZoneInfo

from dotenv import load_dotenv

# Resolve backend root (backend/agents/scoring_agent/config.py -> backend/) and load .env
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
load_dotenv(PROJECT_ROOT / ".env")

# Output, Logs & Timezone (aligned with serach_agent)
OUTPUT_DIR = Path(os.getenv("OUTPUT_DIR", str(PROJECT_ROOT / "output")))
LOGS_DIR = Path(os.getenv("LOGS_DIR", str(PROJECT_ROOT / "logs")))
IST_TIMEZONE = ZoneInfo("Asia/Kolkata")

# Default input produced by serach_agent
SCORING_INPUT_FILE = Path(
    os.getenv("SCORING_INPUT_FILE", str(OUTPUT_DIR / "latest_candidates.json"))
)

# Public-web enrichment settings (replaces manual LinkedIn/Glassdoor/Crunchbase logins)
SCORING_ENRICH_ENABLED = os.getenv("SCORING_ENRICH_ENABLED", "true").strip().lower() in {
    "1",
    "true",
    "yes",
}
SCORING_ENRICH_MAX_QUERIES_PER_LEAD = int(
    os.getenv("SCORING_ENRICH_MAX_QUERIES_PER_LEAD", "2")
)
SCORING_ENRICH_MAX_PAGES_PER_LEAD = int(
    os.getenv("SCORING_ENRICH_MAX_PAGES_PER_LEAD", "2")
)
SCORING_ENRICH_PAUSE_SECONDS = float(os.getenv("SCORING_ENRICH_PAUSE_SECONDS", "1.0"))

# V7 ICP & Gate rules
TARGET_MARKETS = ["US", "UK", "Canada", "Australia", "Europe"]
SCORING_MAX_EMPLOYEE_LIMIT = int(os.getenv("SCORING_MAX_EMPLOYEE_LIMIT", "500"))

# Per V7 Proposal: on-site/in-office posts are valid leads; D4 affects score (0-2) only.
REJECT_ON_ZERO_D4 = os.getenv("REJECT_ON_ZERO_D4", "false").strip().lower() in {
    "1",
    "true",
    "yes",
}

# Core execution/operational/support role keywords across VE's 16 service categories (D1 = 3)
VE_EXECUTION_KEYWORDS: list[str] = [
    "Customer Support",
    "Technical Support",
    "Customer Service",
    "QA Engineer",
    "Software Tester",
    "Implementation Specialist",
    "Operations Associate",
    "Business Development Representative",
    "Customer Account Executive",
    "Virtual Assistant",
    "Executive Assistant",
    "Administrative Assistant",
    "Data Entry",
    "Bookkeeper",
    "Accountant",
    "QuickBooks",
    "Payroll Specialist",
    "Medical Biller",
    "Medical Coder",
    "Paralegal",
    "Legal Assistant",
    "SEO Specialist",
    "PPC Specialist",
    "Digital Marketing",
    "Social Media Manager",
    "Content Writer",
    "Copywriter",
    "Graphic Designer",
    "UI/UX Designer",
    "CAD Drafter",
]

# Keywords indicating staffing, recruiting, BPO, outsourcing, or marketplace firms (Gate reject)
AGENCY_KEYWORDS: tuple[str, ...] = (
    "staffing agency",
    "staffing firm",
    "recruiting agency",
    "recruiting firm",
    "recruitment agency",
    "recruitment firm",
    "talent acquisition firm",
    "headhunting",
    "executive search firm",
    "bpo",
    "business process outsourcing",
    "outsourcing agency",
    "outsourcing firm",
    "manpower",
    "freelance marketplace",
    "talent marketplace",
)

# Normalized country/region aliases accepted under TARGET_MARKETS
TARGET_COUNTRY_ALIASES: set[str] = {
    "us",
    "usa",
    "u.s.",
    "u.s.a.",
    "united states",
    "united states of america",
    "uk",
    "u.k.",
    "united kingdom",
    "great britain",
    "england",
    "scotland",
    "wales",
    "northern ireland",
    "canada",
    "australia",
    "europe",
    "eu",
    "germany",
    "france",
    "netherlands",
    "spain",
    "italy",
    "ireland",
    "sweden",
    "norway",
    "denmark",
    "finland",
    "switzerland",
    "belgium",
    "austria",
    "poland",
    "portugal",
    "czech republic",
    "czechia",
    "romania",
    "estonia",
    "latvia",
    "lithuania",
    "hungary",
    "greece",
    "luxembourg",
}

# V7 17-point decision thresholds
TIER_THRESHOLDS = {
    "HIGH_MIN": 13,   # 13-17 -> KEEP / HIGH
    "MEDIUM_MIN": 9,  # 9-12  -> KEEP / MEDIUM
    "HOLD_MIN": 6,    # 6-8   -> HOLD / MONITOR
}

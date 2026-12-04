"""Configuration, LLM defaults, target rules, and weekday search-query rotation."""

from __future__ import annotations

import os
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from dotenv import load_dotenv

# Resolve backend root (backend/agents/serach_agent/config.py -> backend/) and load .env
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
load_dotenv(PROJECT_ROOT / ".env")

# LLM Settings: Gemini (primary) and Groq (fallback)
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini/gemini-3.5-flash-lite").strip()

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()
GROQ_MODEL = os.getenv("GROQ_MODEL", "groq/llama-3.3-70b-versatile").strip()

LLM_FALLBACK_ENABLED = os.getenv("LLM_FALLBACK_ENABLED", "true").strip().lower() in {
    "1",
    "true",
    "yes",
}

# Search Settings
SEARCH_BACKEND = os.getenv("SEARCH_BACKEND", "ddg").strip().lower()
SERPER_API_KEY = os.getenv("SERPER_API_KEY", "").strip()
SEARCH_MAX_RESULTS = int(os.getenv("SEARCH_MAX_RESULTS", "8"))
MAX_PAGES_TO_PREFETCH = int(os.getenv("MAX_PAGES_TO_PREFETCH", "35"))

# Output, Logs & Timezone
OUTPUT_DIR = Path(os.getenv("OUTPUT_DIR", str(PROJECT_ROOT / "output")))
LOGS_DIR = Path(os.getenv("LOGS_DIR", str(PROJECT_ROOT / "logs")))
IST_TIMEZONE = ZoneInfo("Asia/Kolkata")

# Ideal Customer Profile target markets
TARGET_MARKETS = ["US", "UK", "Canada", "Australia", "Europe"]

# Login-walled or scraping-restricted domains that must never be fetched
BLOCKED_SCRAPE_DOMAINS = (
    "linkedin.com",
    "glassdoor.com",
    "indeed.com",
    "facebook.com",
    "instagram.com",
)

# Freelancer marketplace domains excluded under V7 eligibility gates
MARKETPLACE_DOMAINS = (
    "upwork.com",
    "fiverr.com",
    "toptal.com",
    "freelancer.com",
    "guru.com",
    "peopleperhour.com",
)

# Generic job aggregator directories skipped before LLM extraction to keep yield focused
AGGREGATOR_DOMAINS = (
    "ziprecruiter.com",
    "simplyhired.com",
    "monster.com",
    "talent.com",
    "jooble.org",
    "careerbuilder.com",
    "salary.com",
    "snagajob.com",
)

# Weekday search-query rotation (0 = Monday .. 4 = Friday, 6 queries per day).
# Note: Never add "-onsite" or remote-only filters; both remote and on-site posts count.
QUERY_ROTATION: dict[int, list[str]] = {
    0: [  # Monday
        '"hiring" ("full stack developer" OR "PHP developer" OR "react developer") (site:jobs.lever.co OR site:boards.greenhouse.io) -staffing -agency',
        '("WordPress developer" OR "Shopify developer" OR "Magento developer") "we are hiring" (remote OR onsite) -agency',
        '("iOS developer" OR "android developer" OR "flutter developer") hiring (site:jobs.lever.co OR site:wellfound.com) -staffing',
        '("QA engineer" OR "software tester" OR "automation tester") "multiple openings" -staffing -agency',
        '("IT support specialist" OR "database developer") hiring "small business" -staffing',
        '("embedded software engineer" OR "firmware engineer" OR "PCB designer") hiring -staffing -recruiter',
    ],
    1: [  # Tuesday
        '("machine learning engineer" OR "AI developer" OR "data scientist") hiring (site:jobs.lever.co OR site:boards.greenhouse.io) -staffing',
        '("DevOps engineer" OR "AWS engineer" OR "Salesforce developer") hiring -staffing -agency',
        '("SEO specialist" OR "PPC specialist" OR "Google Ads manager") hiring (remote OR "in office") -agency -staffing',
        '("social media manager" OR "email marketing specialist" OR "digital marketing executive") "we are hiring" -agency',
        '("content writer" OR "copywriter" OR "SEO writer") hiring -agency -staffing',
        '("graphic designer" OR "UI/UX designer" OR "3D animator") hiring site:jobs.lever.co',
    ],
    2: [  # Wednesday
        '("bookkeeper" OR "accountant" OR "QuickBooks") hiring "small business" -staffing -agency',
        '("accounts payable" OR "payroll specialist" OR "tax preparer") hiring -staffing -recruitment',
        '("virtual assistant" OR "executive assistant" OR "administrative assistant") hiring -agency -staffing',
        '("data entry clerk" OR "Excel specialist" OR "operations associate") hiring "multiple positions" -staffing',
        '("customer service representative" OR "customer support specialist") "multiple openings" -staffing -BPO',
        '("HR coordinator" OR "HR generalist" OR "recruitment coordinator") hiring "growing team" -staffing -agency',
    ],
    3: [  # Thursday
        '("paralegal" OR "legal assistant" OR "legal researcher") hiring "law firm" -staffing',
        '("document review" OR "e-discovery" OR "litigation support") hiring legal -staffing',
        '("medical biller" OR "medical coder" OR "insurance verification specialist") hiring -staffing',
        '("revenue cycle" OR "medical billing specialist") "we are hiring" clinic OR practice -staffing',
        '("CAD drafter" OR "HVAC design engineer" OR "MEP engineer") hiring -staffing -recruiter',
        '("structural engineer" OR "civil engineer" OR "electrical design engineer") hiring firm -staffing',
    ],
    4: [  # Friday (high-volume + reposted / still-hiring signals)
        '("web developer" OR "software engineer") "reposted" OR "still hiring" -staffing -agency',
        '("Python developer" OR ".NET developer" OR "Java developer") hiring site:wellfound.com',
        '("performance marketer" OR "marketing automation specialist" OR "content marketer") hiring -agency',
        '("web designer" OR "logo designer" OR "multimedia designer") hiring -agency',
        '("chatbot developer" OR "generative AI engineer" OR "prompt engineer") hiring -staffing',
        '("real estate virtual assistant" OR "ecommerce assistant" OR "lead generation specialist") hiring -agency',
    ],
}


# High-signal ATS expansion queries used when Round 1 yields fewer than target KEEP leads
BACKUP_ATS_QUERIES: list[str] = [
    '("customer support" OR "technical support" OR "operations associate") (site:boards.greenhouse.io OR site:jobs.lever.co OR site:jobs.ashbyhq.com) -staffing',
    '("bookkeeper" OR "accountant" OR "executive assistant" OR "virtual assistant") (site:apply.workable.com OR site:jobs.lever.co OR site:bamboohr.com) -agency',
    '("full stack developer" OR "react developer" OR "python developer" OR "QA engineer") (site:jobs.ashbyhq.com OR site:boards.greenhouse.io) -staffing',
    '("digital marketing" OR "SEO specialist" OR "PPC" OR "content writer") (site:apply.workable.com OR site:jobs.lever.co OR site:wellfound.com) -agency',
]


def get_queries_for_weekday(weekday: int | None = None) -> list[str]:
    """Return the 6 search queries for the given weekday (0=Mon..4=Fri).

    Weekends (5=Sat, 6=Sun) fall back to Friday's list so manual weekend tests still work.
    """
    if weekday is None:
        weekday = datetime.now(IST_TIMEZONE).weekday()
    if weekday not in QUERY_ROTATION:
        weekday = 4
    return list(QUERY_ROTATION[weekday])

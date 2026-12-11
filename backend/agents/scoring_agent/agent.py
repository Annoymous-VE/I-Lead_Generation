"""CrewAI V7 Lead Qualifier (Scoring Agent) definition and task assembly."""

from __future__ import annotations

from typing import Any

from agents.scoring_agent.config import (
    SCORING_MAX_EMPLOYEE_LIMIT,
    TARGET_MARKETS,
    VE_EXECUTION_KEYWORDS,
)


def format_candidate_for_scoring(candidate: dict[str, Any]) -> str:
    """Format normalized candidate and enrichment fields into a clean prompt block."""
    signals = ", ".join(candidate.get("hiring_signals") or []) or "None"
    emp_count = (
        candidate.get("employee_count_verified")
        or candidate.get("employee_count_estimate")
        or "Unknown"
    )
    funding_stage = candidate.get("latest_funding_stage") or "Unknown"
    funding_date = candidate.get("latest_funding_round_date") or "Unknown"
    recency = candidate.get("funding_recency_months")
    recency_text = f"{recency} months ago" if recency is not None else "Unknown"
    reviews = str(candidate.get("reviews_summary") or "None")[:800]
    job_desc = str(candidate.get("job_description") or "")[:1500]
    excerpt = str(candidate.get("page_excerpt") or "")[:1000]

    return (
        "--- JOB INFO ---\n"
        f"Job Title: {candidate.get('job_title', '')}\n"
        f"Work Type: {candidate.get('work_type', 'unknown')}\n"
        f"Open Roles Count: {candidate.get('open_roles_count')}\n"
        f"Reposted: {candidate.get('is_reposted', False)}\n"
        f"Hiring Signals: {signals}\n"
        f"Job Description: {job_desc}\n\n"
        "--- COMPANY INFO ---\n"
        f"Company Name: {candidate.get('company_name', '')}\n"
        f"Website: {candidate.get('company_website', '')}\n"
        f"Country: {candidate.get('country', '')}\n"
        f"Industry / Sector: {candidate.get('sector', '')}\n"
        f"Employees: {emp_count}\n"
        f"Funding Stage: {funding_stage}\n"
        f"Last Funding Date: {funding_date} (Recency: {recency_text})\n"
        f"Company Description: {candidate.get('company_description', '')}\n\n"
        "--- PUBLIC SIGNALS & EXCERPT ---\n"
        f"Reviews / Growth Summary: {reviews}\n"
        f"Page Excerpt: {excerpt}"
    )


def build_scoring_agent_crew(
    candidate: dict[str, Any],
    llm: Any,
    role_keywords: list[str] | None = None,
) -> Any:
    """Assemble the CrewAI V7 Lead Qualifier agent and single-lead scoring task."""
    from crewai import Agent, Crew, Process, Task

    keywords = role_keywords or VE_EXECUTION_KEYWORDS
    roles_str = ", ".join(keywords)
    markets_text = ", ".join(TARGET_MARKETS)
    candidate_block = format_candidate_for_scoring(candidate)

    qualifier = Agent(
        role="V7 Lead Qualifier",
        goal=(
            "Accurately evaluate SMB and mid-sized B2B leads against Virtual Employee's "
            "V7 framework (eligibility gates + D1, D3, D5 scoring dimensions) without "
            "inventing facts."
        ),
        backstory=(
            "You are a senior B2B qualification analyst person for Virtual Employee (VE). "
            "You inspect verified job postings, company descriptions, and public-web "
            "enrichment evidence. You immediately disqualify staffing/recruiting/BPO/outsourcing "
            "agencies and freelancer marketplaces. Both remote and on-site job postings are "
            "valid VE leads—never penalize D1, D3, or D5 solely because a role is on-site."
        ),
        llm=llm,
        max_iter=3,
        verbose=True,
        allow_delegation=False,
    )

    scoring_task = Task(
        description=(
            "Evaluate the following candidate lead and score dimensions D1, D3, and D5.\n\n"
            f"{candidate_block}\n\n"
            "--- ELIGIBILITY CHECK ---\n"
            "If the company description or sector shows the company is ANY of:\n"
            "1. A freelancer/consulting marketplace or talent platform,\n"
            "2. A staffing, recruiting, HR agency, BPO, or outsourcing services firm,\n"
            "then set is_agency_or_marketplace = true and score D1 = 0, D3 = 0, D5 = 0.\n\n"
            "--- SCORING RUBRIC ---\n"
            "D1 - Execution Signal (0-3):\n"
            f"  3 = {roles_str} or similar operational, support, sales, marketing, admin, legal/medical, or execution role VE offers\n"
            "  2 = Technical IC roles (Software/Web/Mobile Engineer, Developer, Analyst, Data Scientist, DevOps, Architect, CAD/MEP)\n"
            "  1 = Senior/Principal IC or very niche specialist role\n"
            "  0 = C-Suite, VP, Director, Head of, Managing Director, or high-level executive leadership (or agency/marketplace)\n\n"
            "D3 - Company Fit (0-2):\n"
            f"  Target markets: {markets_text}. SMB/mid-sized ideal range <= {SCORING_MAX_EMPLOYEE_LIMIT} employees.\n"
            "  2 = Strong Fit (SaaS/Tech/E-commerce/B2B SMB ~11-300 employees, especially 50-300 or Series A/B, in target market)\n"
            "  1 = Moderate Fit (Valid SMB/mid-sized company in target market, partial fit or incomplete firmographics)\n"
            f"  0 = Poor Fit (Enterprise > {SCORING_MAX_EMPLOYEE_LIMIT} employees, micro 0-10 with no growth, outside target markets, or agency/marketplace)\n\n"
            "D5 - Buying Trigger (0-3):\n"
            "  3 = Strong Trigger (funding < 12 months, explicit understaffed/burnout/backlog, or rapid scaling pressure)\n"
            "  2 = Moderate Trigger (funding >= 12 months, clear growth/expansion signals, or reposted urgent need)\n"
            "  1 = Weak Trigger (active hiring / growing team wording without clear funding or urgency)\n"
            "  0 = No Trigger (no reliable trigger at all, generic evergreen careers text with no signal)\n\n"
            "Return ONLY a valid JSON object (no markdown fences, no commentary) with exact keys:\n"
            '{"D1": <int 0-3>, "D3": <int 0-2>, "D5": <int 0-3>, '
            '"is_agency_or_marketplace": <bool>, '
            '"detected_employee_count": <string or "">, '
            '"detected_funding_stage": <string or "">, '
            '"detected_funding_recency_months": <int or null>, '
            '"Reason": <concise 1-2 sentence explanation>}'
        ),
        expected_output=(
            "A single valid JSON object containing D1, D3, D5, is_agency_or_marketplace, "
            "optional detected firmographics, and Reason."
        ),
        agent=qualifier,
    )

    return Crew(
        agents=[qualifier],
        tasks=[scoring_task],
        process=Process.sequential,
        verbose=True,
    )

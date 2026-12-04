"""CrewAI Lead Finder (Search Agent) definition and task assembly."""

from __future__ import annotations

from typing import Any

from crewai import Agent, Crew, Process, Task

from agents.serach_agent.config import TARGET_MARKETS
from agents.serach_agent.page_fetcher import fetch_public_page
from agents.serach_agent.schema import CANDIDATE_FIELDS
from agents.serach_agent.search_tool import build_search_tool


def build_search_agent_crew(
    queries: list[str],
    llm: Any,
    search_backend: str | None = None,
    pre_collected_context: str = "",
) -> Crew:
    """Assemble the CrewAI Lead Finder agent and search task."""
    search_tool = build_search_tool(backend=search_backend)
    formatted_queries = "\n".join(f"{idx}. {q}" for idx, q in enumerate(queries, start=1))
    markets_text = ", ".join(TARGET_MARKETS)
    fields_text = ", ".join(CANDIDATE_FIELDS[:-1])  # fetched_at is populated by runner

    lead_finder = Agent(
        role="Lead Finder",
        goal=(
            f"Discover SMB and mid-sized companies in {markets_text} publicly showing "
            "active hiring signals (remote, hybrid, or on-site) for roles Virtual Employee (VE) offers."
        ),
        backstory=(
            "You are a B2B market researcher for Virtual Employee (VE). You review public "
            "search hits and verified webpage extracts, optionally check a company's public "
            "website for missing details, and never invent URLs, emails, phones, or company facts. "
            "You skip staffing/recruiting agencies, BPOs, and freelancer marketplaces."
        ),
        tools=[fetch_public_page, search_tool],
        llm=llm,
        max_iter=4 if pre_collected_context.strip() else 12,
        verbose=True,
        allow_delegation=False,
    )

    if pre_collected_context.strip():
        task_intro = (
            "Today's search queries have already been executed and public webpages pre-fetched.\n"
            "Analyze ALL candidate hits below and extract every qualifying SMB/mid-sized lead.\n"
            "Only call 'Fetch public webpage' if a promising company's main website/contact page "
            "still needs verification and is not blocked.\n\n"
            f"=== PRE-COLLECTED SEARCH & PAGE EVIDENCE ===\n{pre_collected_context}\n\n"
        )
    else:
        task_intro = (
            "Run today's approved search queries using the Free web search tool:\n"
            f"{formatted_queries}\n\n"
            "Use 'Fetch public webpage' on promising non-blocked URLs to verify details.\n\n"
        )

    search_task = Task(
        description=(
            f"{task_intro}"
            "Rules:\n"
            "- Include BOTH remote and on-site/in-office job postings.\n"
            f"- Target SMB and mid-sized companies in: {markets_text}.\n"
            "- Skip staffing, recruiting, BPO, outsourcing agencies, and freelancer marketplaces.\n"
            "- Skip job-seeker profiles or generic job-aggregator homepages with no specific employer.\n"
            "- Extract ONLY verified facts from the snippet or page excerpt:\n"
            "  company_name, company_website, country, sector, company_description, employee_count_estimate,\n"
            "  job_title, job_description, work_type ('remote', 'hybrid', 'onsite', or 'unknown'),\n"
            "  hiring_signals (e.g. ['multiple openings', 'reposted']), open_roles_count, is_reposted,\n"
            "  source_url, email, phone, linkedin, instagram, page_excerpt, query_used.\n"
            "- Record unknown string fields as \"\" (never guess or fabricate).\n"
            "- Return ONLY a valid JSON array of objects with these exact keys:\n"
            f"  {fields_text}"
        ),
        expected_output=(
            "A valid JSON array of verified candidate lead objects matching the SearchCandidate schema."
        ),
        agent=lead_finder,
    )

    return Crew(
        agents=[lead_finder],
        tasks=[search_task],
        process=Process.sequential,
        verbose=True,
    )

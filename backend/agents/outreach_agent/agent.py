"""CrewAI V7 Message Drafter (Outreach Agent) definition and task assembly."""

from __future__ import annotations

from typing import Any

from agents.outreach_agent.config import (
    OUTREACH_DM_MAX_WORDS,
    OUTREACH_IDEAL_WORDS,
    VE_BRAND_NAME,
    VE_WEBSITE_URL,
)
from agents.outreach_agent.rules import (
    build_verified_signal_summary,
    get_available_channels,
    select_recommended_channel,
)


def format_lead_for_outreach(lead: dict[str, Any]) -> str:
    """Format a scored lead and verified signals into a structured prompt block."""
    signals = ", ".join(lead.get("hiring_signals") or []) or "None"
    emp_count = (
        lead.get("employee_count_verified")
        or lead.get("employee_count_estimate")
        or "Unknown"
    )
    funding_stage = lead.get("latest_funding_stage") or "Unknown"
    funding_date = lead.get("latest_funding_round_date") or "Unknown"
    reviews = str(lead.get("reviews_summary") or "None")[:600]
    job_desc = str(lead.get("job_description") or "")[:1200]
    excerpt = str(lead.get("page_excerpt") or "")[:800]
    available_channels = ", ".join(get_available_channels(lead)) or "None (website/source only)"
    recommended = select_recommended_channel(lead)
    verified_summary = build_verified_signal_summary(lead)

    return (
        "--- QUALIFIED LEAD SUMMARY ---\n"
        f"Company Name: {lead.get('company_name', '')}\n"
        f"Website: {lead.get('company_website', '')}\n"
        f"Country: {lead.get('country', '')}\n"
        f"Industry / Sector: {lead.get('sector', '')}\n"
        f"Employees: {emp_count}\n"
        f"Funding: {funding_stage} (Date: {funding_date})\n"
        f"V7 Score & Tier: {lead.get('total_score', 0)}/17 — {lead.get('decision', '')} / {lead.get('priority', '')}\n"
        f"V7 Qualification Reason: {lead.get('reason', '')}\n\n"
        "--- HIRING & BUYING SIGNALS ---\n"
        f"Job Title: {lead.get('job_title', '')}\n"
        f"Work Type: {lead.get('work_type', 'unknown')}\n"
        f"Open Roles Count: {lead.get('open_roles_count')}\n"
        f"Reposted: {lead.get('is_reposted', False)}\n"
        f"Hiring Signals: {signals}\n"
        f"Verified Signal Summary: {verified_summary}\n"
        f"Job Description: {job_desc}\n"
        f"Reviews / Scaling Context: {reviews}\n"
        f"Page Excerpt: {excerpt}\n\n"
        "--- OUTREACH CHANNELS ---\n"
        f"Primary Channel: {recommended}\n"
        f"Available Public Channels: {available_channels}"
    )


def build_outreach_agent_crew(
    lead: dict[str, Any],
    llm: Any,
) -> Any:
    """Assemble the CrewAI V7 Message Drafter agent and single-lead drafting task."""
    from crewai import Agent, Crew, Process, Task

    lead_block = format_lead_for_outreach(lead)
    work_type = str(lead.get("work_type") or "unknown").strip().lower()

    if work_type in {"onsite", "unknown"}:
        work_type_guidance = (
            "The role is posted as on-site or does not state remote. Respectfully acknowledge their "
            "active hiring need and position Virtual Employee's dedicated remote staff (pre-vetted, "
            "working in their time zone, faster onboarding, lower overhead) as a flexible parallel "
            "or alternative option—never criticize in-office hiring."
        )
    else:
        work_type_guidance = (
            "The role is remote or hybrid. Emphasize Virtual Employee's speed-to-hire for dedicated "
            "remote specialists working in their exact time zone without recruiting overhead."
        )

    drafter = Agent(
        role="V7 Message Drafter",
        goal=(
            f"Write a concise, personalized ~{OUTREACH_IDEAL_WORDS}-word first-touch outreach draft "
            f"for {VE_BRAND_NAME} ({VE_WEBSITE_URL}) grounded strictly in verified lead signals, "
            "ready for a human sales executive to review and approve."
        ),
        backstory=(
            f"You are a senior B2B outreach copywriter for {VE_BRAND_NAME} (VE). "
            "You never send messages directly and never fabricate names, stats, case studies, "
            "URLs, or contact info. Your drafts feel human, specific, and respectful—quoting a real "
            "signal from the prospect's own post and ending with a low-friction soft question."
        ),
        llm=llm,
        max_iter=3,
        verbose=True,
        allow_delegation=False,
    )

    draft_task = Task(
        description=(
            "Create a personalized first-touch outreach package for a human sales executive to review.\n\n"
            f"{lead_block}\n\n"
            "--- STRICT WRITING RULES ---\n"
            f"1. Sender Persona: {VE_BRAND_NAME} (dedicated remote staff across engineering, support, "
            "ops, finance, marketing, legal/medical, and VA roles—same time-zone overlap, lower cost, "
            "fast onboarding).\n"
            f"2. Work-Type Positioning: {work_type_guidance}\n"
            "3. Signal Personalization: Explicitly reference or quote ONE verified signal from the lead "
            "record above (e.g., their exact job title, multiple openings, reposted role, funding round, "
            "or scaling pressure). Never invent facts or metrics.\n"
            f"4. draft_body length: Aim for ~{OUTREACH_IDEAL_WORDS} words (stay within 75-105 words). "
            "No bullet lists, no buzzword fluff, no ALL-CAPS.\n"
            "5. Soft CTA: End draft_body with a single soft, low-friction question ending in '?' "
            "(e.g., asking if they are open to seeing 2-3 vetted profiles or having a brief 15-minute chat).\n"
            f"6. Links & Placeholders: If you include a URL, ONLY {VE_WEBSITE_URL} is allowed—never "
            "include any other URL. Do NOT use placeholder brackets like [Name] or {{company}}; address "
            "the hiring team naturally (e.g., 'Hi Acme team,').\n"
            "7. Multi-channel helpers for the human sales executive:\n"
            f"   - dm_variant: A conversational LinkedIn/Instagram DM version (<= {OUTREACH_DM_MAX_WORDS} words) "
            "referencing the same verified signal and ending with '?'.\n"
            "   - call_opener: A natural 1-2 sentence phone opener for a same-morning call.\n\n"
            "Return ONLY a valid JSON object (no markdown fences, no commentary) with exact keys:\n"
            '{"draft_subject": <concise 5-9 word email subject>, '
            '"draft_body": <~90-word personalized outreach message ending with ?>, '
            '"dm_variant": <short DM version <= 60 words>, '
            '"call_opener": <1-2 sentence phone opener>, '
            '"quoted_signal": <the exact verified signal referenced>, '
            '"notes": <optional 1-line note for the sales executive>}'
        ),
        expected_output=(
            "A single valid JSON object with draft_subject, draft_body, dm_variant, "
            "call_opener, quoted_signal, and notes."
        ),
        agent=drafter,
    )

    return Crew(
        agents=[drafter],
        tasks=[draft_task],
        process=Process.sequential,
        verbose=True,
    )

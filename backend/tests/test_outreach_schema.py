"""Tests for Outreach Agent schema normalization and LLM JSON parsing."""

import json

from agents.outreach_agent.schema import (
    OUTREACH_LEAD_FIELDS,
    REVIEW_SHEET_COLUMNS,
    load_scored_leads_payload,
    parse_llm_outreach_response,
)
from agents.scoring_agent.schema import SCORED_LEAD_FIELDS


def test_outreach_schema_extends_scored_lead_fields():
    for field in SCORED_LEAD_FIELDS:
        assert field in OUTREACH_LEAD_FIELDS
    assert "recommended_channel" in OUTREACH_LEAD_FIELDS
    assert "draft_body" in OUTREACH_LEAD_FIELDS
    assert "status" in OUTREACH_LEAD_FIELDS
    assert REVIEW_SHEET_COLUMNS == [
        "date",
        "tier",
        "score",
        "d1_execution_signal",
        "d2_hiring_intent",
        "d3_company_fit",
        "d4_remote_readiness",
        "d5_buying_trigger",
        "d6_repost_bonus",
        "d7_enrichment_confidence",
        "name",
        "country",
        "need",
        "signal",
        "source_url",
        "email",
        "phone",
        "linkedin",
        "instagram",
        "channel",
        "draft_subject",
        "draft_body",
        "approve",
        "status",
        "notes",
    ]


def test_load_scored_leads_payload_handles_envelope_and_list(tmp_path):
    envelope_file = tmp_path / "latest_scored_leads.json"
    envelope_file.write_text(
        json.dumps(
            {
                "run_at_ist": "2026-12-03T14:44:25+05:30",
                "scored_leads": [
                    {
                        "company_name": "Alpha SaaS",
                        "job_title": "Customer Support Specialist",
                        "work_type": "Remote",
                        "total_score": 15,
                        "decision": "keep",
                        "priority": "high",
                        "source_url": "https://alphasaas.example/jobs/1/",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    meta, leads = load_scored_leads_payload(envelope_file)
    assert meta["run_at_ist"] == "2026-12-03T14:44:25+05:30"
    assert len(leads) == 1
    assert leads[0]["decision"] == "KEEP"
    assert leads[0]["priority"] == "HIGH"
    assert leads[0]["work_type"] == "remote"
    assert leads[0]["source_url"] == "https://alphasaas.example/jobs/1"

    raw_list_file = tmp_path / "raw_list.json"
    raw_list_file.write_text(
        json.dumps([{"company_name": "Beta Co", "job_title": "QA Engineer", "decision": "HOLD"}]),
        encoding="utf-8",
    )
    meta2, leads2 = load_scored_leads_payload(raw_list_file)
    assert meta2 == {}
    assert len(leads2) == 1
    assert leads2[0]["company_name"] == "Beta Co"


def test_parse_llm_outreach_response_handles_think_blocks_and_errors():
    raw = (
        "<think>Drafting concise VE message...</think>\n"
        "```json\n"
        '{"draft_subject": "Dedicated support specialist for Alpha SaaS", '
        '"draft_body": "Hi Alpha SaaS team, noticed you are hiring for Customer Support. Would you be open to a quick chat?", '
        '"dm_variant": "Hi Alpha SaaS team — saw your Customer Support opening. Open to seeing 2-3 vetted profiles?", '
        '"call_opener": "Hi, calling about your Customer Support opening at Alpha SaaS.", '
        '"quoted_signal": "Hiring Customer Support Specialist", '
        '"notes": "Strong SaaS fit."}\n'
        "```"
    )
    parsed = parse_llm_outreach_response(raw)
    assert parsed["parse_error"] is False
    assert parsed["draft_subject"] == "Dedicated support specialist for Alpha SaaS"
    assert parsed["draft_body"].endswith("?")
    assert parsed["quoted_signal"] == "Hiring Customer Support Specialist"

    bad = parse_llm_outreach_response("not valid json")
    assert bad["parse_error"] is True
    assert bad["draft_body"] == ""

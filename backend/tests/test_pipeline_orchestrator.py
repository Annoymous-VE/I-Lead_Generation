"""End-to-end mocked tests for Master Pipeline Orchestrator."""

import csv
import json
from dataclasses import dataclass

from pipeline.orchestrator import run_full_pipeline


@dataclass(frozen=True)
class _FakeChoice:
    provider: str
    model_name: str
    llm: object


class _FakeCrew:
    def __init__(self, response_text: str):
        self._response_text = response_text

    def kickoff(self) -> str:
        return self._response_text


def test_run_full_pipeline_backfills_until_target_and_persists_all_outputs(tmp_path):
    out_dir = tmp_path / "output"
    logs_dir = tmp_path / "logs"

    round_counter = {"count": 0}

    def fake_search(weekday=None, output_dir=None, logs_dir=None, skip_dedup=False, queries_override=None, llm_runner=None):
        round_counter["count"] += 1
        if round_counter["count"] == 1:
            candidates = [
                {
                    "company_name": "Alpha SaaS",
                    "company_website": "https://alphasaas.example",
                    "country": "US",
                    "job_title": "Customer Support Specialist",
                    "job_description": "Remote support role.",
                    "work_type": "remote",
                    "hiring_signals": ["multiple openings"],
                    "open_roles_count": 3,
                    "source_url": "https://alphasaas.example/jobs/1",
                    "email": "careers@alphasaas.example",
                    "page_excerpt": "Alpha SaaS hiring Customer Support Specialist",
                }
            ]
        else:
            candidates = [
                {
                    "company_name": "Beta Health",
                    "company_website": "https://betahealth.example",
                    "country": "US",
                    "job_title": "Medical Biller",
                    "job_description": "Full-time medical biller.",
                    "work_type": "remote",
                    "hiring_signals": ["reposted"],
                    "is_reposted": True,
                    "source_url": "https://betahealth.example/jobs/2",
                    "email": "hr@betahealth.example",
                    "page_excerpt": "Beta Health hiring Medical Biller",
                },
                {
                    "company_name": "Gamma Hold",
                    "company_website": "https://gammahold.example",
                    "country": "US",
                    "job_title": "Civil Engineer",
                    "job_description": "Civil engineer role.",
                    "work_type": "onsite",
                    "source_url": "https://gammahold.example/jobs/3",
                    "page_excerpt": "Gamma Hold hiring Civil Engineer",
                },
            ]
        return {"run_at_ist": "2026-12-04T10:00:00+05:30", "candidates": candidates}

    def fake_scoring(output_dir=None, logs_dir=None, enrich=True, limit=None, llm_runner=None, candidates_override=None, search_meta_override=None, max_workers=3, input_path=None):
        scored = []
        for c in (candidates_override or []):
            copy = dict(c)
            if copy["company_name"] == "Gamma Hold":
                copy.update({"total_score": 7, "decision": "HOLD", "priority": "MONITOR", "reason": "Hold"})
            else:
                copy.update({"total_score": 14, "decision": "KEEP", "priority": "HIGH", "reason": "Strong fit"})
            scored.append(copy)
        return {"run_at_ist": "2026-12-04T10:01:00+05:30", "scored_leads": scored}

    def fake_verify(leads):
        out = []
        for l in leads:
            copy = dict(l)
            copy["verification_status"] = "VERIFIED"
            out.append(copy)
        return out

    def fake_llm_runner(run_fn):
        choice = _FakeChoice(provider="gemini", model_name="gemini/test", llm=object())
        return run_fn(choice), choice

    # Mock Outreach Crew so no real LLM call happens
    from agents.outreach_agent import runner as outreach_runner

    draft_body = " ".join(["word"] * 85) + "?"
    orig_builder = outreach_runner.build_outreach_agent_crew

    def fake_outreach_fn(**kwargs):
        kwargs["crew_builder"] = lambda lead, llm: _FakeCrew(
            json.dumps(
                {
                    "draft_subject": f"Support for {lead['company_name']}",
                    "draft_body": draft_body,
                    "dm_variant": f"Hi {lead['company_name']}, open to remote support?",
                    "call_opener": f"Hi, calling about {lead['company_name']}'s role.",
                    "quoted_signal": "active hiring",
                    "notes": "Verified",
                }
            )
        )
        return outreach_runner.run_outreach_pipeline(**kwargs)

    manifest = run_full_pipeline(
        weekday=0,
        output_dir=out_dir,
        logs_dir=logs_dir,
        target_leads=2,
        max_rounds=2,
        search_fn=fake_search,
        scoring_fn=fake_scoring,
        verify_fn=fake_verify,
        outreach_fn=fake_outreach_fn,
        llm_runner=fake_llm_runner,
    )

    assert manifest["search_rounds_executed"] == 2
    assert manifest["verified_keep_count"] == 2
    assert manifest["outreach_drafted_count"] == 2
    assert (out_dir / "latest_pipeline_manifest.json").exists()
    assert (out_dir / "latest_candidates.json").exists()
    assert (out_dir / "latest_scored_leads.json").exists()
    assert (out_dir / "latest_outreach.json").exists()
    assert (out_dir / "today_rows.csv").exists()
    assert (out_dir / "daily_leads.csv").exists()

    with (out_dir / "daily_leads.csv").open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    # 2 KEEP drafted + 1 HOLD logged
    assert len(rows) == 3
    assert orig_builder is not None

"""Tests for deterministic Lead Verifier checks."""

from pipeline.verifier import verify_lead


def test_verify_lead_marks_live_grounded_lead_verified():
    lead = {
        "company_name": "Alpha SaaS",
        "company_website": "https://alphasaas.example",
        "job_title": "Customer Support Specialist",
        "source_url": "https://alphasaas.example/jobs/1",
        "email": "careers@alphasaas.example, noreply@alphasaas.example",
        "linkedin": "https://www.linkedin.com/company/alphasaas",
        "decision": "KEEP",
        "priority": "HIGH",
        "page_excerpt": "Alpha SaaS is hiring a Customer Support Specialist.",
    }

    def fake_fetch(url: str):
        return {"url": url, "text_excerpt": "Alpha SaaS is hiring a Customer Support Specialist."}

    result = verify_lead(lead, page_fetcher=fake_fetch)
    assert result["verification_status"] == "VERIFIED"
    assert result["email"] == "careers@alphasaas.example"
    assert result["decision"] == "KEEP"


def test_verify_lead_rejects_expired_or_404_postings():
    lead = {
        "company_name": "Closed Corp",
        "job_title": "Bookkeeper",
        "source_url": "https://closed.example/jobs/9",
        "decision": "KEEP",
        "priority": "MEDIUM",
        "page_excerpt": "Closed Corp hiring Bookkeeper",
    }

    def fake_fetch_expired(url: str):
        return {"url": url, "text_excerpt": "Sorry, this job is no longer available."}

    expired_res = verify_lead(lead, page_fetcher=fake_fetch_expired)
    assert expired_res["verification_status"] == "UNVERIFIED"
    assert expired_res["decision"] == "REJECT"

    def fake_fetch_404(url: str):
        return {"url": url, "error": "HTTP 404 fetching page."}

    dead_res = verify_lead(lead, page_fetcher=fake_fetch_404)
    assert dead_res["verification_status"] == "UNVERIFIED"
    assert dead_res["decision"] == "REJECT"

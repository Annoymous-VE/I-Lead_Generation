"""Tests for public webpage fetching, safety guards, and signal extraction."""

from agents.serach_agent.page_fetcher import (
    detect_repost_hint,
    detect_work_type_hint,
    extract_public_page_info,
    fetch_public_page_raw,
    format_prefetched_context,
    is_blocked_domain,
    is_marketplace_domain,
    is_private_or_local_url,
    prefetch_hits,
)


def test_domain_and_ssrf_guards():
    assert is_blocked_domain("https://www.linkedin.com/company/acme") is True
    assert is_blocked_domain("https://www.glassdoor.com/Reviews/acme") is True
    assert is_blocked_domain("https://jobs.lever.co/acme") is False

    assert is_marketplace_domain("https://www.upwork.com/jobs/123") is True
    assert is_marketplace_domain("https://acme.example/careers") is False

    assert is_private_or_local_url("http://localhost:8080/admin") is True
    assert is_private_or_local_url("http://127.0.0.1/test") is True
    assert is_private_or_local_url("http://192.168.1.10/info") is True
    assert is_private_or_local_url("ftp://example.com/file") is True
    assert is_private_or_local_url("https://acme.example/careers") is False


def test_fetch_public_page_raw_rejects_blocked_before_network():
    blocked = fetch_public_page_raw("https://www.linkedin.com/jobs/view/123")
    assert "error" in blocked
    local = fetch_public_page_raw("http://127.0.0.1:11434/api")
    assert "error" in local


def test_extract_public_page_info_extracts_contacts_and_hints():
    html = """
    <html>
      <head><title>Careers at Acme Health</title></head>
      <body>
        <h1>Medical Billing Specialist (On-Site)</h1>
        <p>We have multiple openings on our growing team.</p>
        <a href="mailto:careers@acmehealth.example">Email us</a>
        <a href="tel:+1-555-0199">Call us</a>
        <a href="https://www.linkedin.com/company/acme-health">LinkedIn</a>
      </body>
    </html>
    """
    info = extract_public_page_info(html, "https://acmehealth.example/careers")
    assert info["title"] == "Careers at Acme Health"
    assert info["emails"] == "careers@acmehealth.example"
    assert info["phones"] == "+1-555-0199"
    assert info["linkedin"] == "https://www.linkedin.com/company/acme-health"
    assert info["instagram"] == ""
    assert info["work_type_hint"] == "onsite"
    assert info["repost_hint"] is True
    assert info["is_marketplace"] is False


def test_work_type_and_repost_detectors():
    assert detect_work_type_hint("Fully Remote opportunity") == "remote"
    assert detect_work_type_hint("Hybrid 2 days in office") == "hybrid"
    assert detect_work_type_hint("In-office role in Austin") == "onsite"
    assert detect_work_type_hint("Full-time accountant needed") == "unknown"
    assert detect_repost_hint("Reposted 2 days ago - still hiring") is True


def test_prefetch_hits_caps_fetches_and_formats_context():
    hits = [
        {"query": "q1", "title": "LinkedIn", "url": "https://www.linkedin.com/jobs/1", "snippet": "LI"},
        {"query": "q1", "title": "Acme", "url": "https://acme.example/jobs/1", "snippet": "Hiring dev"},
        {"query": "q2", "title": "Beta", "url": "https://beta.example/jobs/2", "snippet": "Hiring QA"},
    ]

    def fake_fetcher(url):
        return {
            "url": url,
            "title": "Job Page",
            "emails": "hr@acme.example",
            "phones": "",
            "linkedin": "",
            "instagram": "",
            "work_type_hint": "remote",
            "repost_hint": False,
            "text_excerpt": "We are hiring a remote developer.",
        }

    enriched = prefetch_hits(hits, max_pages=1, fetcher=fake_fetcher)
    assert len(enriched) == 3
    assert enriched[0]["page_info"]["skipped"] == "login-walled domain"
    assert enriched[1]["page_info"]["emails"] == "hr@acme.example"
    assert enriched[2]["page_info"] == {}

    context = format_prefetched_context(enriched)
    assert "Candidate Hit #2" in context
    assert "hr@acme.example" in context


"""Regression tests for D7 'Unknown' bug and expanded headcount regexes."""

from agents.scoring_agent.enricher import extract_employee_count
from agents.scoring_agent.rules import combine_lead_score, score_d7_enrichment_confidence


def test_unknown_placeholders_do_not_inflate_d7_score():
    candidate = {
        "company_name": "Timmons Group",
        "country": "United States",
        "job_title": "Civil Engineer",
        "job_description": "Civil design role.",
        "employee_count_estimate": "Unknown",
        "employee_count_verified": "Unknown",
        "latest_funding_stage": "Unknown",
        "reviews_summary": "N/A",
    }
    assert score_d7_enrichment_confidence(candidate) == 0

    scored = combine_lead_score(
        candidate,
        {
            "D1": 2,
            "D3": 1,
            "D5": 1,
            "detected_employee_count": "Unknown",
            "detected_funding_stage": "Unknown",
            "Reason": "Moderate engineering fit.",
        },
    )
    assert scored["d7_enrichment_confidence"] == 0
    assert scored["employee_count_verified"] == "Unknown"


def test_extract_employee_count_handles_linkedin_and_company_size_patterns():
    label1, count1 = extract_employee_count("Timmons Group | 1,001-5,000 employees on LinkedIn")
    assert label1 == "1,001-5,000"
    assert count1 == 5000

    label2, count2 = extract_employee_count("Company size: 51-200")
    assert label2 == "51-200"
    assert count2 == 200

    label3, count3 = extract_employee_count("Growing startup with headcount of 150")
    assert label3 == "150"
    assert count3 == 150

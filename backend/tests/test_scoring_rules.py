"""Tests for V7 deterministic scoring rules, gates, and 17-point tier decisions."""

from agents.scoring_agent.rules import (
    combine_lead_score,
    evaluate_eligibility_gates,
    get_decision,
    is_target_market,
    score_d2_hiring_intent,
    score_d4_remote_readiness,
    score_d6_repost_bonus,
    score_d7_enrichment_confidence,
)
from agents.scoring_agent.schema import normalize_input_candidate


def test_target_market_matching_avoids_substring_false_positives():
    assert is_target_market("United States") is True
    assert is_target_market("UK") is True
    assert is_target_market("Germany") is True
    assert is_target_market("") is True  # unknown is not hard-rejected
    assert is_target_market("India") is False
    assert is_target_market("Russia") is False  # 'us' substring must not match Russia


def test_deterministic_dimensions_and_17_point_max():
    lead = normalize_input_candidate(
        {
            "company_name": "Acme Cloud",
            "country": "United States",
            "job_title": "Customer Support Specialist",
            "job_description": "Handle customer tickets.",
            "work_type": "remote",
            "open_roles_count": 3,
            "is_reposted": True,
            "employee_count_verified": "120",
            "latest_funding_stage": "Series A",
            "reviews_summary": "Rapidly growing team, understaffed support queue",
        }
    )
    d2 = score_d2_hiring_intent(lead)
    d4 = score_d4_remote_readiness(lead)
    d6 = score_d6_repost_bonus(d2, is_reposted=True)
    d7 = score_d7_enrichment_confidence(lead)

    assert d2 == 3
    assert d4 == 2
    assert d6 == 2
    assert d7 == 2

    scored = combine_lead_score(
        lead,
        {"D1": 3, "D3": 2, "D5": 3, "is_agency_or_marketplace": False, "Reason": "Ideal V7 fit."},
        scored_at="2026-12-03T14:40:00+05:30",
    )
    assert scored["total_score"] == 17
    assert scored["decision"] == "KEEP"
    assert scored["priority"] == "HIGH"
    assert scored["gate_failures"] == []


def test_onsite_post_is_not_rejected_under_v7():
    lead = normalize_input_candidate(
        {
            "company_name": "Midwest Dental Billing",
            "country": "US",
            "job_title": "Medical Biller",
            "job_description": "In-office medical billing role.",
            "work_type": "onsite",
            "open_roles_count": 0,  # mirrors serach_agent unknown count on live career page
            "employee_count_verified": "45",
            "latest_funding_stage": "Bootstrapped",
            "reviews_summary": "Growing clinic network",
        }
    )
    scored = combine_lead_score(
        lead,
        {"D1": 3, "D3": 2, "D5": 2, "is_agency_or_marketplace": False, "Reason": "Good SMB fit."},
    )
    # D1=3, D2=1, D3=2, D4=0, D5=2, D6=0, D7=2 -> total=10 -> KEEP MEDIUM
    assert scored["d4_remote_readiness"] == 0
    assert scored["total_score"] == 10
    assert scored["decision"] == "KEEP"
    assert scored["priority"] == "MEDIUM"


def test_eligibility_gates_and_critical_zero_rejections():
    agency_lead = normalize_input_candidate(
        {
            "company_name": "Apex Staffing Agency",
            "sector": "Staffing & Recruiting",
            "country": "US",
            "job_title": "Full Stack Developer",
            "source_url": "https://apexstaffing.example/jobs/1",
        }
    )
    gates = evaluate_eligibility_gates(agency_lead)
    assert any("Staffing" in g for g in gates)

    enterprise_lead = normalize_input_candidate(
        {
            "company_name": "Giant Corp",
            "country": "US",
            "job_title": "QA Engineer",
            "employee_count_estimate": "1,500 employees",
            "source_url": "https://giant.example/jobs/1",
        }
    )
    assert any("Enterprise" in g for g in evaluate_eligibility_gates(enterprise_lead))

    zero_trigger = normalize_input_candidate(
        {
            "company_name": "Quiet Co",
            "country": "UK",
            "job_title": "Bookkeeper",
            "work_type": "remote",
        }
    )
    rejected = combine_lead_score(
        zero_trigger,
        {"D1": 3, "D3": 2, "D5": 0, "is_agency_or_marketplace": False, "Reason": "No trigger."},
    )
    assert rejected["decision"] == "REJECT"
    assert rejected["priority"] == "-"
    assert "Buying Trigger is 0" in rejected["reason"]


def test_decision_tier_thresholds():
    assert get_decision(17) == ("KEEP", "HIGH")
    assert get_decision(13) == ("KEEP", "HIGH")
    assert get_decision(12) == ("KEEP", "MEDIUM")
    assert get_decision(9) == ("KEEP", "MEDIUM")
    assert get_decision(8) == ("HOLD", "MONITOR")
    assert get_decision(6) == ("HOLD", "MONITOR")
    assert get_decision(5) == ("REJECT", "-")

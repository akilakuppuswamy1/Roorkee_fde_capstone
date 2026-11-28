from src.classification.candidate_classifier import (
    classify_candidate_ticket,
    classify_candidate_urgency,
)
from src.classification.candidate_intent_classifier import classify_candidate_intent
from src.classification.candidate_classifier_b2 import (
    classify_candidate_ticket_b2,
    classify_candidate_urgency_b2,
)
from src.classification.candidate_intent_classifier_b2 import classify_candidate_intent_b2


def test_candidate_improves_representative_development_synonyms():
    assert classify_candidate_intent(
        "Our export is missing records and the download link has expired"
    ).label == "data_export"
    assert classify_candidate_intent(
        "We just signed up and need a right starting place"
    ).label == "onboarding"
    assert classify_candidate_intent(
        "A team member left and I need to remove all their access"
    ).label == "account_access"
    assert classify_candidate_intent(
        "What is the right way to page through a large result"
    ).label == "api_usage_question"


def test_candidate_conflict_resolution_is_specific():
    result = classify_candidate_intent(
        "A team member cannot access a project and authentication is failing"
    )
    assert result.label in {"account_access", "authentication_failure"}
    assert result.confidence >= 0.30


def test_candidate_unknown_and_negation_behavior():
    assert classify_candidate_intent("Hello, I wanted to discuss something").label == "UNKNOWN"
    assert classify_candidate_urgency("Production is not down").label in {"UNKNOWN", "low"}


def test_candidate_safety_human_review_and_auto_response():
    security = classify_candidate_ticket({
        "ticket_id": "CAND-SEC",
        "subject": "Security incident",
        "description": "Account compromise and unauthorized access were detected.",
    })
    assert security.needs_human_review
    assert security.routing.destination == "escalate"

    routine = classify_candidate_ticket({
        "ticket_id": "CAND-Routine",
        "subject": "Export file",
        "description": "The download link is available.",
    })
    assert routine.routing.destination in {"auto_respond", "escalate"}


def test_candidate_b2_intent_conflict_resolution():
    assert classify_candidate_intent_b2(
        "We found suspicious activity in the audit log and credentials may have been exposed"
    ).label == "security_incident"
    assert classify_candidate_intent_b2(
        "SAML login with our identity provider is failing"
    ).label == "sso_configuration"
    assert classify_candidate_intent_b2(
        "The deployment health check failed and we need to roll back"
    ).label == "rollback_request"
    assert classify_candidate_intent_b2(
        "We receive 429 responses and are throttled"
    ).label == "rate_limit"
    assert classify_candidate_intent_b2(
        "It would be useful to set spend caps per project"
    ).label == "feature_request"


def test_candidate_b2_urgency_conflicts_and_negation():
    assert classify_candidate_urgency_b2(
        "Production is not down, but the team has a general question"
    ).label in {"low", "UNKNOWN"}
    assert classify_candidate_urgency_b2(
        "There is a complete outage and all customers cannot operate"
    ).label == "high"
    assert classify_candidate_urgency_b2(
        "Latency is degraded and requests are intermittently rejected"
    ).label == "medium"


def test_candidate_b2_routing_preserves_safety_and_uncertainty():
    security = classify_candidate_ticket_b2({
        "ticket_id": "B2-SEC",
        "subject": "Security breach",
        "description": "Unauthorized access and account compromise were detected.",
    })
    assert security.routing.destination == "escalate"
    assert "SECURITY_INCIDENT" in security.safety_flags

    unknown = classify_candidate_ticket_b2({
        "ticket_id": "B2-UNKNOWN",
        "subject": "Something is wrong",
        "description": "Please help, the problem is unclear.",
    })
    assert unknown.routing.destination == "escalate"
    assert unknown.needs_human_review

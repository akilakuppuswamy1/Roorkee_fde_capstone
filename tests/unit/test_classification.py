from src.classification.classifier import classify_ticket, classify_batch
from src.classification.intent_classifier import classify_intent
from src.classification.urgency_classifier import classify_urgency
from src.classification.complexity_classifier import classify_complexity
from src.classification.routing_classifier import classify_routing
from src.classification.safety import detect_safety_flags


def test_intent_known_feature_request_and_bug():
    assert classify_intent("Please add a dark mode feature to the dashboard").label == "feature_request"
    assert classify_intent("The API returns an unexpected exception and is crashed").label == "UNKNOWN"


def test_intent_competing_ambiguous_and_unknown():
    ambiguous = classify_intent("API billing integration is slow")
    assert ambiguous.label in {"api_usage_question", "billing_query", "integration_help", "performance_degradation"}
    unknown = classify_intent("Hello, I wanted to discuss something")
    assert unknown.label == "UNKNOWN"


def test_urgency_outage_security_negation_and_normal():
    assert classify_urgency("Production is down for all customers").label == "high"
    assert classify_urgency("A security breach exposed account credentials").label == "high"
    assert classify_urgency("Production is not down").label == "UNKNOWN"
    assert classify_urgency("Please answer this general question when convenient").label == "low"


def test_complexity_levels_and_unknown():
    assert classify_complexity("How do I reset a password?").label == "SIMPLE"
    assert classify_complexity("Traceback error during configuration; please troubleshoot").label == "MODERATE"
    assert classify_complexity("Cross-system integration migration across distributed services").label == "COMPLEX"
    assert classify_complexity("I need assistance").label == "UNKNOWN"


def test_routing_security_billing_tier_and_unknown():
    security = detect_safety_flags("A security incident exposed an account compromise")[0]
    assert classify_routing(
        classify_intent("security"),
        classify_urgency("immediately"),
        classify_complexity("security"),
        security,
    ).destination == "escalate"

    billing = detect_safety_flags("I dispute this unauthorized charge")[0]
    assert classify_routing(
        classify_intent("billing"), classify_urgency("soon"),
        classify_complexity("simple"), billing,
    ).destination == "escalate"

    assert classify_routing(
        classify_intent("password reset"), classify_urgency("normal"),
        classify_complexity("how do i"), [],
    ).destination == "auto_respond"


def test_safety_flags_and_human_review():
    ticket = {
        "ticket_id": "SAFE-1",
        "subject": "Security incident",
        "description": "Account compromise and unauthorized login were detected.",
    }
    result = classify_ticket(ticket)
    assert "SECURITY_INCIDENT" in result.safety_flags
    assert "ACCOUNT_COMPROMISE" in result.safety_flags
    assert result.needs_human_review
    assert result.routing.destination == "escalate"


def test_confidence_is_bounded_and_no_evidence_is_low():
    assert classify_intent("API API API").confidence <= 0.95
    unknown = classify_intent("hello")
    assert 0.0 <= unknown.confidence <= 0.3
    assert unknown.label == "UNKNOWN"


def test_single_and_batch_classification_preserve_identity():
    ticket = {"ticket_id": "T-1", "subject": "Password reset", "description": "I cannot log in."}
    original = dict(ticket)
    result = classify_ticket(ticket)
    assert result.ticket_id == "T-1"
    assert result.original_record == original
    assert ticket == original

    batch = classify_batch([ticket, "invalid", {"subject": "General question"}])
    assert batch["statistics"]["input_count"] == 3
    assert batch["statistics"]["classification_count"] == 2
    assert batch["statistics"]["failed_count"] == 1
    assert batch["failures"][0]["record_index"] == 1


def test_determinism_and_preprocessed_input():
    ticket = {"ticket_id": "DET-1", "subject": "API failure", "description": "GET /api/v2 returned 500"}
    first = classify_ticket(ticket).model_dump()
    second = classify_ticket(ticket).model_dump()
    assert first == second

from src.preprocessing.text_cleaning import basic_normalize, optional_clean, safe_text_cleanup
from src.preprocessing.normalization import normalize_ticket
from src.preprocessing.feature_extraction import prepare_features
from src.preprocessing.data_quality import assess_data_quality


def test_text_cleaning_handles_none_empty_unicode_and_preserves_technical_text():
    assert basic_normalize(None) == ""
    assert basic_normalize("   ") == ""
    assert basic_normalize("  Ticket\r\n  \r\nfor  API  ") == "Ticket\n\nfor API"
    assert safe_text_cleanup("https://example.com/api/v2  \nError: code 500") == (
        "https://example.com/api/v2\nError: code 500"
    )
    assert basic_normalize("மின்னஞ்சல் வழக்கு") == "மின்னஞ்சல் வழக்கு"
    assert optional_clean("line one\nline two", collapse_lines=True) == "line one line two"


def test_ticket_normalization_preserves_original_unknown_fields_and_issues():
    record = {
        "ticketId": "SYN-001",
        "title": "Cannot login",
        "details": "Error 401",
        "priority": 3,
        "future_field": {"keep": True},
    }
    result = normalize_ticket(record)
    assert result["normalized"]["ticket_id"] == "SYN-001"
    assert result["normalized"]["subject"] == "Cannot login"
    assert result["normalized"]["description"] == "Error 401"
    assert result["unknown_fields"] == {"future_field": {"keep": True}}
    assert result["_original_record"] == record
    assert any(issue["code"] == "unexpected_field_type"
               for issue in result["normalization_issues"])


def test_feature_extraction_is_deterministic_and_technical():
    normalized = normalize_ticket({
        "id": "SYN-002",
        "subject": "API failure",
        "description": "GET /api/v2/orders returned 500 at https://example.com",
        "channel": "Email",
        "customer_tier": "Enterprise",
    })
    first = prepare_features(normalized)
    second = prepare_features(normalized)
    assert first == second
    assert first["text_length"] == len(first["normalized_ticket_text"])
    assert first["word_count"] == len(first["normalized_ticket_text"].split())
    assert first["has_url"]
    assert first["has_error_indicator"]
    assert first["has_technical_identifier"]
    assert first["channel_normalized"] == "email"
    assert first["customer_tier_normalized"] == "enterprise"


def test_data_quality_reports_duplicates_missing_fields_and_bad_types():
    records = [
        {"ticket_id": "SYN-1", "subject": "  API down with an excessively long diagnostic subject ", "description": "Error 500"},
        {"ticket_id": "SYN-1", "subject": "  API down ", "description": "Error 500"},
        {"subject": " ", "description": None, "channel": object()},
        "not-a-record",
    ]
    report = assess_data_quality(records, max_text_length=20)
    codes = {finding["code"] for finding in report["findings"]}
    assert "duplicate_identifier" in codes
    assert "missing_identifier" in codes
    assert "missing_subject" in codes
    assert "missing_description" in codes
    assert "invalid_record_structure" in codes
    assert "suspicious_whitespace" in codes
    assert "excessively_long_content" in codes

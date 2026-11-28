from src.preprocessing.pipeline import process_tickets


def test_synthetic_ticket_pipeline_end_to_end():
    synthetic_records = [
        {
            "ticket_id": "SYNTH-001",
            "subject": "VPN connection failure",
            "description": "Traceback at /api/v2/session. https://example.invalid/status",
            "channel": "email",
            "customer_tier": "standard",
            "custom_metadata": "synthetic",
        },
        {
            "ticket_id": "SYNTH-002",
            "subject": "Password reset",
            "description": "Version 3.14.5 reset URL did not open.",
            "channel": "chat",
        },
    ]
    result = process_tickets(synthetic_records)
    assert result["source_status"] == "UNVERIFIED_SCHEMA_INDEPENDENT"
    assert result["statistics"] == {
        "input_count": 2, "processed_count": 2, "failed_count": 0
    }
    assert result["processed"][0]["features"]["has_url"]
    assert result["processed"][0]["features"]["has_error_indicator"]
    assert result["processed"][0]["original_record"] == synthetic_records[0]

from src.preprocessing.pipeline import process_ticket, process_tickets


def test_process_ticket_preserves_original_and_is_deterministic():
    record = {
        "ticket_id": "SYN-100",
        "subject": "Reset password",
        "description": "The reset URL returns HTTP 401.",
        "extra": "trace",
    }
    first = process_ticket(record)
    second = process_ticket(record)
    assert first["status"] == "processed"
    assert first["output"] == second["output"]
    assert first["output"]["original_record"] == record
    assert first["output"]["unknown_fields"]["extra"] == "trace"


def test_process_multiple_handles_errors_and_empty_dataset():
    records = [
        {"ticket_id": "SYN-1", "subject": "Test", "description": "Error 500"},
        "invalid",
    ]
    result = process_tickets(records)
    assert result["statistics"] == {
        "input_count": 2, "processed_count": 1, "failed_count": 1
    }
    assert result["errors"][0]["record_index"] == 1

    empty = process_tickets([])
    assert empty["statistics"]["input_count"] == 0
    assert empty["quality"]["findings"][0]["code"] == "empty_dataset"


def test_process_tickets_rejects_invalid_top_level_shape():
    result = process_tickets({"ticket": "SYN-1"})
    assert result["statistics"]["processed_count"] == 0
    assert result["errors"][0]["code"] == "invalid_input_structure"

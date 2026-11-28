from src.classification.classifier import classify_batch
from src.preprocessing.pipeline import process_tickets


def test_classification_accepts_stage_5_2_processed_ticket():
    processed = process_tickets([{
        "ticket_id": "INT-1",
        "subject": "Production outage",
        "description": "The production service is down and multiple users cannot operate.",
    }])["processed"][0]

    batch = classify_batch([processed])
    assert batch["statistics"]["classification_count"] == 1
    result = batch["classifications"][0]
    assert result["ticket_id"] == "INT-1"
    assert result["urgency"]["label"] in {"high", "medium", "low", "UNKNOWN"}
    assert result["needs_human_review"]
    assert result["original_record"]["ticket_id"] == "INT-1"


def test_invalid_batch_structure_and_partial_failures():
    invalid = classify_batch({"ticket_id": "not-a-list"})
    assert invalid["statistics"]["failed_count"] == 1
    assert invalid["failures"][0]["code"] == "invalid_input_structure"

    batch = classify_batch([
        {"ticket_id": "GOOD", "subject": "How do I use the API?", "description": "Documentation question"},
        {"ticket_id": "BAD", "subject": 123, "description": []},
    ])
    assert batch["statistics"]["input_count"] == 2
    assert batch["statistics"]["classification_count"] >= 1

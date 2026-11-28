import json
from pathlib import Path

import pytest

from src.evaluation.decision_log import (
    SCHEMA_VERSION,
    DecisionLogError,
    build_decision_record,
    input_fingerprint,
    write_decision_log,
)


def row(ticket_id="T-001", index=0):
    return {
        "source_index": index,
        "ticket_id": ticket_id,
        "evaluation_status": "OK",
        "evaluation_error": None,
        "prediction": {"intent": "api_usage_question", "urgency": "low", "routing": "auto_respond"},
        "confidence": {"intent": 0.9, "urgency": 0.8, "routing": 0.9},
        "classifier_human_review": False,
        "mandatory_classification_veto": False,
        "runtime_retrieval_status": "EVIDENCE_FOUND",
        "runtime_evidence_ids": ["DOC-API:chunk:0001"],
        "processing_failure_category": None,
        "processing_reasons": [],
        "safety_status": "ESCALATE",
        "eligibility_state": "DRAFT_GENERATION_ELIGIBLE",
        "generation_status": "GENERATED",
        "generation_attempts": 1,
        "generation_reason": None,
        "provider_error_category": None,
        "human_review_required": True,
    }


def record(ticket_id="T-001", body="How do I paginate?"):
    return {
        "ticket_id": ticket_id,
        "channel": "chat",
        "subject": "Pagination",
        "body": body,
        "received_at": "2026-11-21T10:00:00Z",
    }


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()]


def test_valid_jsonl_and_schema(tmp_path):
    path = tmp_path / "decisions.jsonl"
    reconciliation = write_decision_log(path, "run-1", [row()], [record()])
    entries = read_jsonl(path)
    assert reconciliation["reconciled"] is True
    assert reconciliation["logged_records"] == 1
    assert entries[0]["schema_version"] == SCHEMA_VERSION
    assert entries[0]["run_id"] == "run-1"
    assert set(entries[0]) >= {
        "decision_id", "timestamp_utc", "ticket_id", "input_fingerprint",
        "classification", "intent", "urgency", "routing", "confidence",
        "retrieval_status", "retrieved_evidence_ids", "eligibility_status",
        "safety_status", "escalation_required", "escalation_reasons",
        "generation_attempted", "provider_invocation_count",
        "provider_invocation_status", "generation_status", "generation_block_reason",
        "validation_status", "provider_error_category", "human_review_required",
        "outcome", "failure_reason",
    }


def test_one_record_per_ticket_and_unique_decisions(tmp_path):
    path = tmp_path / "decisions.jsonl"
    rows = [row("T-001", 0), row("T-002", 1)]
    records = [record("T-001"), record("T-002")]
    reconciliation = write_decision_log(path, "run-2", rows, records)
    entries = read_jsonl(path)
    assert len(entries) == 2
    assert reconciliation["logged_records"] == 2
    assert len({entry["decision_id"] for entry in entries}) == 2


def test_append_keeps_previous_records(tmp_path):
    path = tmp_path / "decisions.jsonl"
    write_decision_log(path, "run-a", [row("T-1", 0)], [record("T-1")])
    write_decision_log(path, "run-b", [row("T-2", 0)], [record("T-2")])
    entries = read_jsonl(path)
    assert [entry["ticket_id"] for entry in entries] == ["T-1", "T-2"]
    assert [entry["run_id"] for entry in entries] == ["run-a", "run-b"]


def test_run_and_decision_ids_are_stable(tmp_path):
    path = tmp_path / "decisions.jsonl"
    write_decision_log(path, "stable-run", [row("T-1", 0)], [record("T-1")])
    first = read_jsonl(path)[0]
    write_decision_log(path, "stable-run", [row("T-1", 0)], [record("T-1")])
    second = read_jsonl(path)[1]
    assert first["decision_id"] == second["decision_id"]


def test_input_fingerprint_has_no_raw_ticket_fields():
    fingerprint = input_fingerprint(record(body="secret-free test body"))
    assert len(fingerprint) == 64
    assert "secret-free test body" not in fingerprint
    assert input_fingerprint(record()) != input_fingerprint(record(body="different"))


def test_null_and_unavailable_fields_are_explicit():
    unavailable = build_decision_record("run-x", {
        "source_index": 0,
        "ticket_id": None,
        "generation_attempts": 0,
        "human_review_required": True,
    }, {})
    assert unavailable["intent"] is None
    assert unavailable["urgency"] is None
    assert unavailable["routing"] is None
    assert unavailable["retrieved_evidence_ids"] == []
    assert unavailable["generation_attempted"] is False


def test_failure_record_is_logged():
    failed = build_decision_record("run-fail", {
        "source_index": 3,
        "ticket_id": "FAIL-1",
        "evaluation_status": "FAILED",
        "evaluation_error": "FROZEN_COMPONENT_FAILURE",
        "processing_failure_category": "classification_error",
        "prediction": {},
        "confidence": {},
        "runtime_retrieval_status": "NOT_RUN",
        "runtime_evidence_ids": [],
        "processing_reasons": ["CLASSIFICATION_ERROR"],
        "safety_status": "ESCALATE",
        "eligibility_state": "PROCESSING_FAILURE",
        "generation_status": "BLOCKED",
        "generation_attempts": 0,
        "human_review_required": True,
    }, record("FAIL-1"))
    assert failed["outcome"] == "failed"
    assert failed["failure_reason"] == "FROZEN_COMPONENT_FAILURE"


def test_log_does_not_contain_raw_customer_text(tmp_path):
    secret = "PRIVATE-CANARY-123456"
    path = tmp_path / "decisions.jsonl"
    write_decision_log(path, "private-run", [row("T-1")], [record("T-1", secret)])
    content = path.read_text(encoding="utf-8")
    assert secret not in content
    assert "PRIVATE-CANARY" not in content


def test_count_mismatch_is_visible(tmp_path):
    with pytest.raises(DecisionLogError, match="COUNT_MISMATCH"):
        write_decision_log(
            tmp_path / "decisions.jsonl",
            "run-mismatch",
            [row("T-1")],
            [record("T-1"), record("T-2")],
        )


def test_logging_error_is_visible(tmp_path):
    parent_file = tmp_path / "not-a-directory"
    parent_file.write_text("blocked", encoding="utf-8")
    with pytest.raises(DecisionLogError, match="DECISION_LOG_WRITE_FAILED"):
        write_decision_log(parent_file / "decisions.jsonl", "run-error", [row()], [record()])

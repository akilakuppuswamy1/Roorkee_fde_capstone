"""Minimal append-only JSONL decision logging for evaluation runs."""
from __future__ import annotations

from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
from typing import Iterable, Mapping


SCHEMA_VERSION = "fde-decision-log-v2"


class DecisionLogError(RuntimeError):
    pass


def input_fingerprint(record):
    """Hash only the runtime input projection; never store raw customer text."""
    if not isinstance(record, Mapping):
        return sha256(b"null").hexdigest()
    projection = {
        key: record.get(key)
        for key in ("ticket_id", "channel", "subject", "body", "received_at")
        if key in record
    }
    try:
        payload = json.dumps(projection, sort_keys=True, ensure_ascii=False,
                             allow_nan=False).encode("utf-8")
    except (TypeError, ValueError):
        payload = json.dumps({
            "ticket_id": record.get("ticket_id") if isinstance(record.get("ticket_id"), str) else None,
            "channel": record.get("channel") if isinstance(record.get("channel"), str) else None,
        }, sort_keys=True).encode("utf-8")
    return sha256(payload).hexdigest()


def _decision_id(run_id, source_index, ticket_id, fingerprint):
    value = dict(run_id=run_id, source_index=source_index,
                 ticket_id=ticket_id, input_fingerprint=fingerprint)
    return sha256(json.dumps(value, sort_keys=True).encode("utf-8")).hexdigest()


def build_decision_record(run_id, row, record):
    source_index = row.get("source_index")
    ticket_id = row.get("ticket_id")
    fingerprint = input_fingerprint(record)
    prediction = row.get("prediction") if isinstance(row.get("prediction"), Mapping) else {}
    confidence = row.get("confidence") if isinstance(row.get("confidence"), Mapping) else {}

    intent = prediction.get("intent")
    urgency = prediction.get("urgency")
    routing = prediction.get("routing")
    classification = {
        "intent": intent,
        "urgency": urgency,
        "routing": routing,
        "confidence": confidence,
        "human_review_required": row.get("classifier_human_review"),
        "mandatory_veto": bool(row.get("mandatory_classification_veto")),
    }

    if row.get("evaluation_status") == "FAILED":
        outcome = "failed"
    elif row.get("generation_status") == "GENERATED":
        outcome = "generated"
    elif row.get("generation_status") in {"BLOCKED", "ABSTAINED"}:
        outcome = "escalated"
    elif row.get("safety_status") == "ESCALATE" or row.get("human_review_required") is True:
        outcome = "escalated"
    else:
        outcome = "unavailable"

    failure_reason = (
        row.get("evaluation_error")
        or row.get("processing_failure_category")
        or row.get("generation_reason")
        or row.get("provider_error_category")
    )

    return {
        "schema_version": SCHEMA_VERSION,
        "run_id": run_id,
        "decision_id": _decision_id(run_id, source_index, ticket_id, fingerprint),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "ticket_id": ticket_id,
        "input_fingerprint": fingerprint,
        "classification": classification,
        "intent": intent,
        "urgency": urgency,
        "routing": routing,
        "confidence": confidence,
        "retrieval_status": row.get("runtime_retrieval_status"),
        "retrieved_evidence_ids": row.get("runtime_evidence_ids")
        if isinstance(row.get("runtime_evidence_ids"), list) else [],
        "eligibility_status": row.get("eligibility_state"),
        "safety_status": row.get("safety_status"),
        "escalation_required": bool(row.get("human_review_required")),
        "escalation_reasons": row.get("processing_reasons")
        if isinstance(row.get("processing_reasons"), list) else [],
        "generation_attempted": bool(row.get("generation_attempts")),
        "provider_invocation_count": int(row.get("generation_attempts", 0))
        if isinstance(row.get("generation_attempts"), int) else 0,
        "provider_invocation_status": (
            "INVOKED_FAILURE" if (
                isinstance(row.get("generation_attempts"), int)
                and row.get("generation_attempts") > 0
                and row.get("provider_error_category") is not None
            )
            else "INVOKED_COMPLETED" if (
                isinstance(row.get("generation_attempts"), int)
                and row.get("generation_attempts") > 0
            )
            else "NOT_INVOKED"
        ),
        "generation_status": row.get("generation_status"),
        "generation_block_reason": (
            row.get("generation_reason")
            if row.get("generation_status") in {"BLOCKED", "ABSTAINED"}
            else None
        ),
        "validation_status": row.get("validation_status"),
        "provider_error_category": row.get("provider_error_category"),
        "human_review_required": bool(row.get("human_review_required")),
        "outcome": outcome,
        "failure_reason": failure_reason,
    }


def write_decision_log(path, run_id, rows, records):
    path = Path(path)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        log = path.open("a", encoding="utf-8", newline="\n")
    except OSError as exc:
        raise DecisionLogError(f"DECISION_LOG_WRITE_FAILED: {exc}") from None

    written = 0
    decision_ids = set()
    run_ids = set()
    try:
        with log:
            for row, record in zip(rows, records):
                entry = build_decision_record(run_id, row, record)
                serialized = json.dumps(entry, sort_keys=True, ensure_ascii=False,
                                        allow_nan=False)
                log.write(serialized + "\n")
                log.flush()
                decision_ids.add(entry["decision_id"])
                run_ids.add(entry["run_id"])
                written += 1
    except (OSError, TypeError, ValueError) as exc:
        raise DecisionLogError(f"DECISION_LOG_WRITE_FAILED: {exc}") from None

    if written != len(rows) or written != len(records):
        raise DecisionLogError(
            f"DECISION_LOG_COUNT_MISMATCH: rows={len(rows)} records={len(records)} written={written}"
        )
    if len(decision_ids) != written:
        raise DecisionLogError("DECISION_ID_UNIQUE_COUNT_MISMATCH")
    if run_ids != {run_id}:
        raise DecisionLogError("DECISION_LOG_RUN_ID_MISMATCH")

    reconciliation = {
        "schema_version": SCHEMA_VERSION,
        "run_id": run_id,
        "input_records": len(records),
        "logged_records": written,
        "unique_decision_ids": len(decision_ids),
        "reconciled": written == len(records) and len(decision_ids) == written,
        "log_path": str(path),
    }
    return reconciliation

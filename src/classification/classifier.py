from __future__ import annotations

from collections import Counter
from copy import deepcopy
from typing import Any, Iterable

from src.preprocessing.pipeline import process_ticket

from .complexity_classifier import classify_complexity
from .intent_classifier import classify_intent
from .models import ClassificationResult
from .routing_classifier import classify_routing
from .rules_engine import normalize_text
from .safety import detect_safety_flags
from .urgency_classifier import classify_urgency


class TicketClassifier:
    def classify(self, ticket: Any) -> ClassificationResult:
        if not isinstance(ticket, dict):
            raise TypeError("Ticket input must be a mapping.")

        original = deepcopy(ticket)
        preprocessed = "normalized" in ticket and "features" in ticket and "original_record" in ticket
        if preprocessed:
            processed = ticket
            normalized = processed["normalized"]
            features = processed["features"]
            original_record = processed["original_record"]
        else:
            processed = process_ticket(ticket, 0)
            if processed["status"] != "processed":
                raise ValueError(processed["error"]["message"])
            normalized = processed["output"]["normalized"]
            features = processed["output"]["features"]
            original_record = processed["output"]["original_record"]

        subject = str(normalized.get("subject") or "")
        description = str(normalized.get("description") or "")
        text = normalize_text("\n".join(part for part in (subject, description) if part))

        ticket_id = normalized.get("ticket_id")
        if ticket_id is None:
            ticket_id = original_record.get("ticket_id") or original_record.get("ticketId") or original_record.get("id")
        ticket_id = str(ticket_id) if ticket_id is not None else None

        missing_information = not description
        intent = classify_intent(text)
        urgency = classify_urgency(text)
        complexity = classify_complexity(text, features)
        safety_flags, safety_evidence = detect_safety_flags(text, missing_information)
        low_confidence = any(
            result.confidence < 0.30
            for result in (intent, urgency, complexity)
        )
        if low_confidence and "LOW_CLASSIFICATION_CONFIDENCE" not in safety_flags:
            safety_flags.append("LOW_CLASSIFICATION_CONFIDENCE")

        needs_human_review = bool(
            {"SECURITY_INCIDENT", "ACCOUNT_COMPROMISE", "DATA_LOSS",
             "BILLING_DISPUTE", "COMPLIANCE_REVIEW", "PRODUCTION_OUTAGE"} & set(safety_flags)
            or urgency.label == "high"
            or low_confidence
            or missing_information
        )
        routing = classify_routing(intent, urgency, complexity, safety_flags)
        if needs_human_review:
            routing.destination = "escalate"

        result = ClassificationResult(
            ticket_id=ticket_id,
            intent=intent,
            urgency=urgency,
            complexity=complexity,
            routing=routing,
            safety_flags=sorted(set(safety_flags)),
            needs_human_review=needs_human_review,
            original_record=original_record,
        )
        if safety_evidence and intent.evidence:
            intent.evidence.extend(safety_evidence)
        return result


def classify_ticket(ticket: Any) -> ClassificationResult:
    return TicketClassifier().classify(ticket)


def _ticket_identity(ticket: Any, index: int) -> str | None:
    if not isinstance(ticket, dict):
        return None
    source = ticket.get("original_record") if "original_record" in ticket else ticket
    if not isinstance(source, dict):
        return None
    for key in ("ticket_id", "ticketId", "id", "identifier", "case_id"):
        value = source.get(key)
        if value is not None:
            return str(value)
    return None


def classify_batch(tickets: Iterable[Any] | Any) -> dict[str, Any]:
    if not isinstance(tickets, list):
        return {
            "classifications": [],
            "failures": [{"ticket_id": None, "record_index": None,
                          "code": "invalid_input_structure",
                          "message": "Expected a list of ticket records."}],
            "statistics": {"input_count": 0, "classification_count": 0,
                           "failed_count": 1, "human_review_count": 0,
                           "intent_distribution": {}, "urgency_distribution": {},
                           "routing_distribution": {}},
        }

    classifications: list[ClassificationResult] = []
    failures: list[dict[str, Any]] = []
    classifier = TicketClassifier()
    for index, ticket in enumerate(tickets):
        try:
            classifications.append(classifier.classify(ticket))
        except Exception as exc:
            failures.append({
                "ticket_id": _ticket_identity(ticket, index),
                "record_index": index,
                "code": type(exc).__name__,
                "message": str(exc),
            })

    payloads = [item.model_dump() for item in classifications]
    intent_counts = Counter(item["intent"]["label"] for item in payloads)
    urgency_counts = Counter(item["urgency"]["label"] for item in payloads)
    routing_counts = Counter(item["routing"]["destination"] for item in payloads)
    human_review = sum(1 for item in payloads if item["needs_human_review"])
    return {
        "classifications": payloads,
        "failures": failures,
        "statistics": {
            "input_count": len(tickets),
            "classification_count": len(classifications),
            "failed_count": len(failures),
            "human_review_count": human_review,
            "intent_distribution": dict(sorted(intent_counts.items())),
            "urgency_distribution": dict(sorted(urgency_counts.items())),
            "routing_distribution": dict(sorted(routing_counts.items())),
        },
    }

from __future__ import annotations

import re
from copy import deepcopy
from typing import Any

from src.preprocessing.pipeline import process_ticket

from .candidate_intent_classifier import classify_candidate_intent
from .complexity_classifier import classify_complexity
from .models import ClassificationResult, DimensionResult, RoutingResult
from .routing_classifier import classify_routing
from .rules_engine import normalize_text
from .safety import detect_safety_flags


URGENT_HIGH = re.compile(
    r"\b(?:immediately|asap|production (?:is )?down|complete outage|cannot operate|data loss|"
    r"security breach|account compromised|all customers|deadline|blocking|urgent|unable to work)\b",
    re.IGNORECASE,
)
URGENT_MEDIUM = re.compile(
    r"\b(?:degraded|intermittent|soon|sla|outage|multiple users|not able|failing|failed|rejected)\b",
    re.IGNORECASE,
)
URGENT_LOW = re.compile(
    r"\b(?:general question|not urgent|how (?:do|can)|getting started|when convenient|question)\b",
    re.IGNORECASE,
)


def classify_candidate_urgency(text: str) -> DimensionResult:
    high = bool(URGENT_HIGH.search(text))
    medium = bool(URGENT_MEDIUM.search(text))
    low = bool(URGENT_LOW.search(text))
    matches = [("high", high), ("medium", medium), ("low", low)]
    fired = [(label, weight) for label, weight in matches if weight]
    if not fired:
        return DimensionResult(label="UNKNOWN", confidence=0.10,
                               evidence=["No candidate urgency evidence matched"],
                               rule_ids=["CAND-URG-UNK"])
    if high:
        return DimensionResult(label="high", confidence=0.86,
                               evidence=["Candidate high-urgency signal matched"],
                               rule_ids=["CAND-URG-HIGH"])
    if medium:
        return DimensionResult(label="medium", confidence=0.74,
                               evidence=["Candidate medium-urgency signal matched"],
                               rule_ids=["CAND-URG-MEDIUM"])
    return DimensionResult(label="low", confidence=0.68,
                           evidence=["Candidate low-urgency signal matched"],
                           rule_ids=["CAND-URG-LOW"])


class CandidateTicketClassifier:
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
        intent = classify_candidate_intent(text)
        urgency = classify_candidate_urgency(text)
        complexity = classify_complexity(text, features)
        safety_flags, safety_evidence = detect_safety_flags(text, missing_information)

        low_confidence = intent.confidence < 0.30 or urgency.confidence < 0.30 or complexity.confidence < 0.30
        if low_confidence and "LOW_CLASSIFICATION_CONFIDENCE" not in safety_flags:
            safety_flags.append("LOW_CLASSIFICATION_CONFIDENCE")

        needs_human_review = bool(
            {"SECURITY_INCIDENT", "ACCOUNT_COMPROMISE", "DATA_LOSS",
             "BILLING_DISPUTE", "COMPLIANCE_REVIEW", "PRODUCTION_OUTAGE"} & set(safety_flags)
            or urgency.label == "high"
            or low_confidence
            or missing_information
        )

        escalate = bool(
            needs_human_review
            or intent.label == "UNKNOWN"
            or complexity.label in {"COMPLEX", "UNKNOWN"}
        )
        if escalate:
            routing = RoutingResult(
                destination="escalate",
                confidence=0.84,
                reason=["Candidate safety, ambiguity, or insufficient evidence requires escalation"],
                rule_ids=["CAND-RTE-ESCALATE"],
            )
        else:
            routing = RoutingResult(
                destination="auto_respond",
                confidence=max(0.68, min(intent.confidence, urgency.confidence)),
                reason=["No safety or escalation condition matched"],
                rule_ids=["CAND-RTE-AUTO"],
            )

        result = ClassificationResult(
            ticket_id=ticket_id,
            intent=intent,
            urgency=urgency,
            complexity=complexity,
            routing=routing,
            safety_flags=sorted(set(safety_flags)),
            needs_human_review=needs_human_review,
            classification_version="0.2.0",
            original_record=original_record,
        )
        if safety_evidence and intent.evidence:
            intent.evidence.extend(safety_evidence)
        return result


def classify_candidate_ticket(ticket: Any) -> ClassificationResult:
    return CandidateTicketClassifier().classify(ticket)

from __future__ import annotations

import re
from copy import deepcopy
from typing import Any

from src.preprocessing.pipeline import process_ticket

from .candidate_intent_classifier_b2 import classify_candidate_intent_b2
from .complexity_classifier import classify_complexity
from .models import ClassificationResult, DimensionResult, RoutingResult
from .rules_engine import apply_rules, normalize_text, Rule
from .safety import detect_safety_flags


URGENT_HIGH_B2 = re.compile(
    r"\b(?:production (?:is )?down|complete outage|cannot operate|cannot (?:work|use)|data loss|"
    r"security breach|account compromised|all (?:customers|users)|blocking|urgent|immediately|"
    r"asap|right now|broken checkout|need(?:s)? .* (?:quickly|urgently)|get back to (?:the )?previous|"
    r"suspicious activity|credentials? (?:may have been |were )?exposed|wrong credentials?|"
    r"service unavailable)\b",
    re.IGNORECASE,
)
URGENT_MEDIUM_B2 = re.compile(
    r"\b(?:degraded|intermittent|soon|sla|outage|multiple (?:users|customers)|not able|"
    r"failing|failed|rejected|throttled|429|stopped|not resumed|started (?:yesterday|this morning|today)|"
    r"latency|gradually|memory usage|throughput|slow|timeout|error(?:s)?|stalled)\b",
    re.IGNORECASE,
)
URGENT_LOW_B2 = re.compile(
    r"\b(?:general question|not urgent|how (?:do|can)|could you|can i|what (?:is|are|does)|"
    r"where (?:is|are|should)|when convenient|getting started|please explain|please tell)\b",
    re.IGNORECASE,
)


def classify_candidate_urgency_b2(text: str) -> DimensionResult:
    negated_down = bool(re.search(r"\b(?:production is not down|not (?:a )?(?:outage|down))\b", text, re.IGNORECASE))
    high = bool(URGENT_HIGH_B2.search(text)) and not negated_down
    medium = bool(URGENT_MEDIUM_B2.search(text))
    low = bool(URGENT_LOW_B2.search(text))

    if high:
        return DimensionResult(
            label="high",
            confidence=0.86,
            evidence=["CAND2-URG-HIGH: Explicit high-impact or immediate-action signal"],
            rule_ids=["CAND2-URG-HIGH"],
        )
    if medium:
        return DimensionResult(
            label="medium",
            confidence=0.76,
            evidence=["CAND2-URG-MEDIUM: Degradation, interruption, or time-bound operational impact"],
            rule_ids=["CAND2-URG-MEDIUM"],
        )
    if low:
        return DimensionResult(
            label="low",
            confidence=0.72,
            evidence=["CAND2-URG-LOW: Informational or ordinary-question signal"],
            rule_ids=["CAND2-URG-LOW"],
        )
    return DimensionResult(
        label="UNKNOWN",
        confidence=0.10,
        evidence=["CAND2-URG-UNK: No candidate urgency evidence matched"],
        rule_ids=["CAND2-URG-UNK"],
    )


class CandidateTicketClassifierB2:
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
        intent = classify_candidate_intent_b2(text)
        urgency = classify_candidate_urgency_b2(text)
        complexity = classify_complexity(text, features)
        safety_flags, safety_evidence = detect_safety_flags(text, missing_information)

        low_confidence = intent.confidence < 0.30 or urgency.confidence < 0.30 or complexity.confidence < 0.30
        if low_confidence and "LOW_CLASSIFICATION_CONFIDENCE" not in safety_flags:
            safety_flags.append("LOW_CLASSIFICATION_CONFIDENCE")

        critical_safety = bool(
            {"SECURITY_INCIDENT", "ACCOUNT_COMPROMISE", "DATA_LOSS",
             "BILLING_DISPUTE", "COMPLIANCE_REVIEW", "PRODUCTION_OUTAGE"}
            & set(safety_flags)
        )
        needs_human_review = bool(
            critical_safety
            or urgency.label == "high"
            or low_confidence
            or missing_information
            or intent.label == "UNKNOWN"
        )

        safe_to_auto = bool(
            not critical_safety
            and not missing_information
            and intent.label != "UNKNOWN"
            and intent.confidence >= 0.68
            and urgency.label in {"medium", "low"}
            and urgency.confidence >= 0.68
            and complexity.label in {"SIMPLE", "MODERATE"}
            and complexity.confidence >= 0.40
        )

        if safe_to_auto:
            routing = RoutingResult(
                destination="auto_respond",
                confidence=max(0.68, min(intent.confidence, urgency.confidence)),
                reason=["Known non-safety intent and sufficient urgency/complexity evidence support a routine response"],
                rule_ids=["CAND2-RTE-AUTO"],
            )
        else:
            routing = RoutingResult(
                destination="escalate",
                confidence=0.84,
                reason=["Safety, ambiguity, uncertainty, high impact, or insufficient evidence requires escalation"],
                rule_ids=["CAND2-RTE-ESCALATE"],
            )

        result = ClassificationResult(
            ticket_id=ticket_id,
            intent=intent,
            urgency=urgency,
            complexity=complexity,
            routing=routing,
            safety_flags=sorted(set(safety_flags)),
            needs_human_review=needs_human_review,
            classification_version="0.2.2",
            original_record=original_record,
        )
        if safety_evidence and intent.evidence:
            intent.evidence.extend(safety_evidence)
        return result


def classify_candidate_ticket_b2(ticket: Any) -> ClassificationResult:
    return CandidateTicketClassifierB2().classify(ticket)

from __future__ import annotations

from .models import DimensionResult, RoutingResult


def classify_routing(
    intent: DimensionResult,
    urgency: DimensionResult,
    complexity: DimensionResult,
    safety_flags: list[str],
) -> RoutingResult:
    reasons: list[str] = []
    rule_ids: list[str] = []

    escalate = bool(
        {"SECURITY_INCIDENT", "ACCOUNT_COMPROMISE", "DATA_LOSS",
         "BILLING_DISPUTE", "COMPLIANCE_REVIEW", "PRODUCTION_OUTAGE"}
        & set(safety_flags)
        or urgency.label == "high"
        or intent.confidence < 0.30
        or complexity.label == "UNKNOWN"
        or complexity.label == "COMPLEX"
    )
    if escalate:
        reasons.append("Safety, high-impact, or low-confidence evidence requires escalation")
        rule_ids.append("RTE-ESCALATE")
        return RoutingResult(destination="escalate", confidence=0.82,
                             reason=reasons, rule_ids=rule_ids)
    reasons.append("No escalation condition matched")
    rule_ids.append("RTE-AUTO")
    return RoutingResult(destination="auto_respond", confidence=0.68,
                         reason=reasons, rule_ids=rule_ids)

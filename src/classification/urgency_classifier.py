from __future__ import annotations

from .confidence import aggregate_label_strength, rule_confidence
from .models import DimensionResult
from .rules_engine import Rule, apply_rules


URGENCY_RULES = (
    Rule("URG-001", "high", r"\b(?:production impact|complete outage|service is down|production (?:is )?down|data loss|ransomware|security breach|account compromised|cannot operate|deadline|immediately|all customers)\b", 0.90, "High-impact urgency signal"),
    Rule("URG-002", "medium", r"\b(?:urgent|asap|degraded|intermittent|soon|blocking|sla|outage|unable to work|multiple users)\b", 0.72, "Medium urgency signal"),
    Rule("URG-003", "low", r"\b(?:general question|not urgent|question|how (?:do|can) I|when convenient|getting started)\b", 0.52, "Low urgency signal"),
)


def classify_urgency(text: str) -> DimensionResult:
    fired, evidence = apply_rules(text, URGENCY_RULES)
    scored = aggregate_label_strength([(r.label, r.strength) for r in fired])
    if not scored:
        return DimensionResult(label="UNKNOWN", confidence=0.10, evidence=["No urgency evidence matched"], rule_ids=[])
    ranked = sorted(scored.items(), key=lambda item: (-item[1], item[0]))
    winner, strength = ranked[0]
    opposing = sum(1 for label in scored if label != winner)
    rules = [r for r in fired if r.label == winner]
    confidence = rule_confidence(strength, opposing, applicable_count=len(rules))
    return DimensionResult(label=winner, confidence=confidence, evidence=evidence,
                           rule_ids=sorted({r.rule_id for r in rules}))

from __future__ import annotations

from .models import DimensionResult


def classify_complexity(text: str, features: dict | None = None) -> DimensionResult:
    text_lower = text.lower()
    evidence: list[str] = []
    rule_ids: list[str] = []
    score = {"SIMPLE": 0.0, "MODERATE": 0.0, "COMPLEX": 0.0}

    simple_terms = ("how do i", "documentation", "password reset", "where can i", "single setting")
    moderate_terms = ("troubleshoot", "traceback", "error", "failed", "retry", "configuration")
    complex_terms = ("cross-system", "across", "multiple services", "integration", "migration",
                     "distributed", "compliance", "security", "data loss")
    for term in simple_terms:
        if term in text_lower:
            score["SIMPLE"] += 0.30
            evidence.append(f"Simple-question signal: {term}")
            rule_ids.append("CMP-SIMPLE")
    for term in moderate_terms:
        if term in text_lower:
            score["MODERATE"] += 0.28
            evidence.append(f"Troubleshooting signal: {term}")
            rule_ids.append("CMP-MODERATE")
    for term in complex_terms:
        if term in text_lower:
            score["COMPLEX"] += 0.34
            evidence.append(f"Cross-system/impact signal: {term}")
            rule_ids.append("CMP-COMPLEX")

    if features:
        if features.get("has_technical_identifier"):
            score["COMPLEX"] += 0.10
        if features.get("has_error_indicator"):
            score["MODERATE"] += 0.12
            evidence.append("Feature extraction found an error indicator")

    if not evidence:
        return DimensionResult(label="UNKNOWN", confidence=0.10,
                               evidence=["No complexity signals matched"], rule_ids=[])
    winner = max(score, key=score.get)
    strength = min(0.90, 0.40 + score[winner])
    return DimensionResult(label=winner, confidence=round(strength, 2),
                           evidence=evidence, rule_ids=sorted(set(rule_ids)))

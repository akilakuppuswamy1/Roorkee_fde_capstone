from __future__ import annotations

import re

from .models import DimensionResult
from .candidate_intent_classifier_candidate_b import CANDIDATE_INTENT_RULES
from .rules_engine import apply_rules


def classify_candidate_intent_b2(text: str) -> DimensionResult:
    normalized = re.sub(r"\s+", " ", text.strip().lower())

    security = bool(re.search(
        r"\b(?:security incident|breach|suspicious activity|unauthori(?:zed|sed) (?:access|login|transaction)|"
        r"credentials? (?:may have been |were )?exposed|account (?:was |has been )?compromised)\b",
        normalized,
    ))
    if security:
        return DimensionResult(
            label="security_incident",
            confidence=0.94,
            evidence=["CAND2-SEC: Security/suspicious-activity context takes precedence over generic authentication/compliance words"],
            rule_ids=["CAND2-SEC"],
        )

    sso = bool(re.search(
        r"\b(?:saml|sso|single sign[- ]on|identity provider)\b",
        normalized,
    ))
    if sso:
        return DimensionResult(
            label="sso_configuration",
            confidence=0.92,
            evidence=["CAND2-SSO: Explicit SSO/SAML/identity-provider configuration context"],
            rule_ids=["CAND2-SSO"],
        )

    rollback = bool(re.search(
        r"\b(?:rollback|roll back|revert to|previous (?:version|revision))\b",
        normalized,
    ))
    if rollback:
        return DimensionResult(
            label="rollback_request",
            confidence=0.92,
            evidence=["CAND2-ROLLBACK: Explicit rollback/reversion request"],
            rule_ids=["CAND2-ROLLBACK"],
        )

    deployment = bool(re.search(
        r"\b(?:health check (?:failed|failing|timeout)|build(?:s)?(?: are| is| now)? failing|"
        r"deployment (?:failed|failing|reaches running|rolls back)|release (?:is |was )?(?:causing|broken)|"
        r"deploy(?:ment)? (?:error|errors|failure|failed)|roll(?:ing)? back)\b",
        normalized,
    ))
    if deployment:
        return DimensionResult(
            label="deployment_failure",
            confidence=0.90,
            evidence=["CAND2-DEPLOY: Deployment/release failure context takes precedence over latency or timeout symptoms"],
            rule_ids=["CAND2-DEPLOY"],
        )

    rate_limit = bool(re.search(
        r"\b(?:429|rate limit|too many requests|throttled|throttling|request limit)\b",
        normalized,
    ))
    if rate_limit:
        return DimensionResult(
            label="rate_limit",
            confidence=0.92,
            evidence=["CAND2-RATE: Explicit rate-limit or throttling signal"],
            rule_ids=["CAND2-RATE"],
        )

    feature = bool(re.search(
        r"\b(?:would be useful|would like to|feature request|set (?:a )?spend limit)\b",
        normalized,
    ))
    if feature:
        return DimensionResult(
            label="feature_request",
            confidence=0.90,
            evidence=["CAND2-FEATURE: Explicit feature/product-enhancement request"],
            rule_ids=["CAND2-FEATURE"],
        )

    fired, evidence = apply_rules(normalized, CANDIDATE_INTENT_RULES)
    if not fired:
        from .intent_classifier import classify_intent
        return classify_intent(normalized)

    scored: dict[str, float] = {}
    for rule in fired:
        scored[rule.label] = max(scored.get(rule.label, 0.0), rule.strength)

    ranked = sorted(scored.items(), key=lambda item: (-item[1], item[0]))
    winner, strength = ranked[0]
    margin = strength - (ranked[1][1] if len(ranked) > 1 else 0.0)
    competitor_count = sum(1 for _, value in ranked[1:] if value >= strength - 0.10)
    if competitor_count:
        confidence = max(0.05, strength - 0.16 - (0.05 * (competitor_count - 1)))
    elif margin >= 0.14:
        confidence = strength
    else:
        confidence = max(0.05, strength - 0.08)
    confidence = round(min(0.95, confidence), 2)
    if confidence < 0.30:
        winner = "UNKNOWN"

    winner_rules = [rule for rule in fired if rule.label == winner]
    evidence_text = [f"{rule.rule_id}: {rule.evidence}" for rule in winner_rules]
    evidence_text.extend(evidence)
    return DimensionResult(
        label=winner,
        confidence=confidence,
        evidence=list(dict.fromkeys(evidence_text)),
        rule_ids=sorted({rule.rule_id for rule in winner_rules}),
    )

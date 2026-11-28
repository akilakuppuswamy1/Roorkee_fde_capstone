from __future__ import annotations

import re

from .models import DimensionResult
from .rules_engine import Rule, apply_rules


CANDIDATE_INTENT_RULES = (
    Rule("CAND-API-USAGE", "api_usage_question",
         r"\b(?:pagination|page (?:through|size)|cursor|paging|large (?:results|extract)|export endpoint|records twice|missing others)\b",
         0.90, "API pagination/usage signal"),
    Rule("CAND-DATA-EXPORT", "data_export",
         r"\b(?:export (?:job|is|missing|still)|download link|expired export|two million records|missing (?:recent )?records|snapshot works|queued)\b",
         0.90, "Data export signal"),
    Rule("CAND-ONBOARDING", "onboarding",
         r"\b(?:getting started|right starting place|new to the platform|where to begin|new account|just signed up|migrat(?:e|ing) (?:an )?(?:existing )?application|first (?:deployment|project)|console has more)\b",
         0.90, "Onboarding/migration signal"),
    Rule("CAND-ACCOUNT", "account_access",
         r"\b(?:cannot (?:see|open|access) (?:a |the )?project|cannot access|group membership|directly assigned roles|departing team member|remove (?:a )?team member|remove (?:all )?(?:his|her|their) access|permission changes|not able to open|permissions? (?:after|changes?|not taking))\b",
         0.90, "Account/project access signal"),
    Rule("CAND-AUTH", "authentication_failure",
         r"\b(?:cannot (?:get |log |sign)|can't (?:get |log |sign)|login|log in|sign in|authenticate|authentication|mfa code|password|credential(?:s)?|401 unauthorized)\b",
         0.88, "Authentication signal"),
    Rule("CAND-DATA-RES", "data_residency",
         r"\b(?:data (?:stored|residen(?:ce|cy)|physically|remain)|backup regions?|replicated outside|primary region|where (?:is|are) (?:our |the )?data|stay in the eu)\b",
         0.90, "Data residency signal"),
    Rule("CAND-CONFIG", "configuration_help",
         r"\b(?:environment variable|staging environment|production configuration|config(?:uration)? differs|override|settings?|where should secrets|secret(?:s)? be stored)\b",
         0.88, "Configuration signal"),
    Rule("CAND-INTEGRATION", "integration_help",
         r"\b(?:connecting (?:our )?(?:ci|pipeline|monitoring)|integration setup|personal key|recommended approach for automation|ci pipeline|monitoring system)\b",
         0.88, "Integration signal"),
    Rule("CAND-WEBHOOK", "webhook_issue",
         r"\b(?:webhook(?:s)?|callback url|signature verification|computing the signature|event delivery|delivery retry)\b",
         0.90, "Webhook signal"),
    Rule("CAND-PERF", "performance_degradation",
         r"\b(?:response times?|95th percentile|throughput|autosc[a]?ling|latency|slow|timeout|degraded|bottleneck|cpu|memory)\b",
         0.86, "Performance signal"),
    Rule("CAND-COMPLIANCE", "compliance_request",
         r"\b(?:compliance review|auditor|audit log|retention period|access records|regulatory|gdpr|hipaa|pci[ -]?dss|retention policy)\b",
         0.90, "Compliance signal"),
    Rule("CAND-UNCLEAR", "unclear_request",
         r"\b(?:it (?:is |isn't |not )?not working|nothing is loading|following up|any update|please help|urgent help needed|we have a problem|something wrong|not sure)\b",
         0.82, "Unclear request signal"),
)


def classify_candidate_intent(text: str) -> DimensionResult:
    fired, evidence = apply_rules(text, CANDIDATE_INTENT_RULES)
    if not fired:
        from .intent_classifier import classify_intent
        return classify_intent(text)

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
    winner_rules = [rule for rule in fired if rule.label == winner]
    if confidence < 0.30:
        winner = "UNKNOWN"

    evidence_text = [f"{rule.rule_id}: {rule.evidence}" for rule in winner_rules]
    evidence_text.extend(evidence)
    return DimensionResult(
        label=winner,
        confidence=confidence,
        evidence=list(dict.fromkeys(evidence_text)),
        rule_ids=sorted({rule.rule_id for rule in winner_rules}),
    )

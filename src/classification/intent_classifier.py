from __future__ import annotations

from .confidence import aggregate_label_strength, rule_confidence
from .models import DimensionResult
from .rules_engine import Rule, apply_rules


INTENT_RULES = (
    Rule("INT-001", "authentication_failure", r"\b(?:password reset|forgot (?:my )?password|cannot (?:log|sign)(?:ging)? in|login failed|401 unauthorized|invalid credentials)\b", 0.86, "Authentication failure signal"),
    Rule("INT-002", "account_access", r"\b(?:locked out|account (?:disabled|locked|suspended)|access (?:my|to) account|mfa|multi-factor|role(?:s)?|permission(?:s)?|invitation)\b", 0.82, "Account access signal"),
    Rule("INT-003", "api_usage_question", r"\b(?:how (?:do|can) i (?:use|call)|api example|sdk example|rest endpoint|api documentation)\b", 0.80, "API usage question"),
    Rule("INT-004", "api_key_issue", r"\b(?:api key|apikey|exposed key|rotate (?:the )?key|401|invalid key)\b", 0.88, "API key signal"),
    Rule("INT-005", "rate_limit", r"\b(?:rate limit|429|too many requests|throttl(?:e|ing)|retry[- ]after)\b", 0.88, "Rate limit signal"),
    Rule("INT-006", "billing_query", r"\b(?:invoice|charged|chargeback|refund|billing|payment|subscription|renewal|price)\b", 0.84, "Billing signal"),
    Rule("INT-007", "quota_or_overage", r"\b(?:quota|overage|limit exceeded|usage limit|plan limit|increase limit)\b", 0.86, "Quota or overage signal"),
    Rule("INT-008", "deployment_failure", r"\b(?:deploy(?:ment|ing)?(?: failed)?|release failed|rollout failed|build (?:failed|fails)|cannot deploy)\b", 0.86, "Deployment failure signal"),
    Rule("INT-009", "rollback_request", r"\b(?:rollback|roll back|revert(?:ed)? (?:release|deployment|version)|previous version)\b", 0.88, "Rollback signal"),
    Rule("INT-010", "configuration_help", r"\b(?:how (?:do|can) i (?:configure|set)|configuration help|environment variable|settings?|dns)\b", 0.80, "Configuration help signal"),
    Rule("INT-011", "sso_configuration", r"\b(?:sso|saml|single sign-on|identity provider|okta|active directory)\b", 0.88, "SSO configuration signal"),
    Rule("INT-012", "integration_help", r"\b(?:integrat(?:ion|e|ing)|third.party|oauth|connector|connect(?:ion)? to)\b", 0.82, "Integration signal"),
    Rule("INT-013", "webhook_issue", r"\b(?:webhook|callback url|signature failed|event delivery)\b", 0.88, "Webhook signal"),
    Rule("INT-014", "performance_degradation", r"\b(?:slow|latency|timeout|high cpu|memory leak|performance|bottleneck|degraded)\b", 0.82, "Performance signal"),
    Rule("INT-015", "database_issue", r"\b(?:database|sql|query timeout|deadlock|replica|postgres|mysql)\b", 0.82, "Database signal"),
    Rule("INT-016", "feature_request", r"\b(?:can (?:you|we) add|could (?:you|we) add|feature request|please add|new capability|enhancement)\b", 0.88, "Feature request signal"),
    Rule("INT-017", "data_export", r"\b(?:export (?:my )?(?:data|dataset)|download (?:my )?data|csv export|data export)\b", 0.88, "Data export signal"),
    Rule("INT-018", "data_residency", r"\b(?:data residency|where (?:is|will) (?:our )?data|region data|data location|sovereignty)\b", 0.88, "Data residency signal"),
    Rule("INT-019", "compliance_request", r"\b(?:gdpr|hipaa|pci[ -]?dss|compliance|regulat(?:ory|ion)|audit|retention policy)\b", 0.88, "Compliance signal"),
    Rule("INT-020", "security_incident", r"\b(?:security incident|breach|account compromise|compromised|unauthorized access|malware|ransomware|vulnerability|exposed key)\b", 0.92, "Security signal"),
    Rule("INT-021", "onboarding", r"\b(?:onboard(?:ing)?|getting started|invite (?:a )?team|create (?:my )?first|set up (?:a )?(?:project|workspace)|new account)\b", 0.82, "Onboarding signal"),
    Rule("INT-022", "unclear_request", r"\b(?:unclear|not sure|don't know|difficult to explain|something wrong|help me)\b", 0.72, "Unclear request signal"),
)


def classify_intent(text: str) -> DimensionResult:
    fired, evidence = apply_rules(text, INTENT_RULES)
    scored: dict[str, float] = aggregate_label_strength([(r.label, r.strength) for r in fired])
    if not scored:
        return DimensionResult(label="UNKNOWN", confidence=0.05, evidence=["No intent rule matched"], rule_ids=[])

    ranked = sorted(scored.items(), key=lambda item: (-item[1], item[0]))
    winner, strength = ranked[0]
    competing = sum(1 for label, value in ranked if label != winner and value >= strength - 0.12)
    winner_rules = [r for r in fired if r.label == winner]
    confidence = rule_confidence(strength, competing, applicable_count=len(winner_rules))
    if confidence < 0.30:
        confidence = 0.30
        winner = "UNKNOWN"
    return DimensionResult(
        label=winner, confidence=confidence, evidence=evidence,
        rule_ids=sorted({r.rule_id for r in winner_rules}),
    )

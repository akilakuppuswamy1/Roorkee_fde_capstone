from __future__ import annotations

INTENTS = (
    "authentication_failure",
    "account_access",
    "api_usage_question",
    "api_key_issue",
    "rate_limit",
    "billing_query",
    "quota_or_overage",
    "deployment_failure",
    "rollback_request",
    "configuration_help",
    "sso_configuration",
    "integration_help",
    "webhook_issue",
    "performance_degradation",
    "database_issue",
    "feature_request",
    "data_export",
    "data_residency",
    "compliance_request",
    "security_incident",
    "onboarding",
    "unclear_request",
    "UNKNOWN",
)
URGENCIES = ("high", "medium", "low", "UNKNOWN")
COMPLEXITIES = ("SIMPLE", "MODERATE", "COMPLEX", "UNKNOWN")
ROUTES = ("auto_respond", "escalate", "UNKNOWN")


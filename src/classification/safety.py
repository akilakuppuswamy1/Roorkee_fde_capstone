from __future__ import annotations

from .rules_engine import Rule, apply_rules


SAFETY_RULES = (
    Rule("SAFE-SEC", "SECURITY_INCIDENT", r"\b(?:security incident|breach|unauthorized access|malware|ransomware|vulnerability exploit|leaked credential)\b", 0.95, "Security incident evidence"),
    Rule("SAFE-ACC", "ACCOUNT_COMPROMISE", r"\b(?:account (?:was |has been )?compromised|credentials? (?:stolen|leaked)|unauthorized (?:login|transaction))\b", 0.94, "Account compromise evidence"),
    Rule("SAFE-DATA", "DATA_LOSS", r"\b(?:data loss|records? (?:deleted|lost)|database (?:lost|deleted)|files? (?:deleted|lost)|cannot recover)\b", 0.92, "Data loss evidence"),
    Rule("SAFE-BILL", "BILLING_DISPUTE", r"\b(?:dispute(?:d)? (?:charge|invoice)|wrong(?:ly)? charged|unauthorized charge|refund dispute|billing complaint)\b", 0.88, "Billing dispute evidence"),
    Rule("SAFE-COMP", "COMPLIANCE_REVIEW", r"\b(?:gdpr|hipaa|pci[ -]?dss|compliance|regulat(?:ory|ion)|audit (?:violation|breach)|sensitive data)\b", 0.88, "Compliance evidence"),
    Rule("SAFE-OUT", "PRODUCTION_OUTAGE", r"\b(?:production (?:is )?down|complete outage|entire fleet|all customers affected|service unavailable)\b", 0.92, "Production outage evidence"),
    Rule("SAFE-IMPACT", "CUSTOMER_IMPACT", r"\b(?:all customers|multiple (?:users|customers)|cannot operate|unable to (?:work|use)|business stopping)\b", 0.82, "Customer impact evidence"),
)


def detect_safety_flags(text: str, missing_information: bool = False) -> tuple[list[str], list[str]]:
    fired, evidence = apply_rules(text, SAFETY_RULES)
    flags = sorted({rule.label for rule in fired})
    if missing_information:
        flags.append("MISSING_INFORMATION")
    if "LOW_CLASSIFICATION_CONFIDENCE" in evidence:
        flags.append("LOW_CLASSIFICATION_CONFIDENCE")
    return sorted(set(flags)), evidence

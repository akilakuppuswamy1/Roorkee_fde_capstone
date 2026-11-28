"""Deterministic routing: answer automatically or escalate, with a readable reason.

Rules are evaluated in a fixed order; the first that applies decides. Same input,
same configuration -> same decision (no randomness, no wall-clock dependence).
"""
from __future__ import annotations

import re
from dataclasses import dataclass

# Safety net independent of the classifier: security language always reaches a person.
# api_key_issue is exempt: key exposure / rotation is answered by DOC-AUTH-004 and labelled auto-answerable.
SECURITY_SIGNAL = re.compile(
    r"\b(?:compromised?|breach(?:ed)?|hacked|unauthori[sz]ed (?:access|login|activity|use)|"
    r"suspicious (?:login|logins|activity|access)|(?:credentials?|keys?|tokens?|passwords?) "
    r"(?:\w+ ){0,3}(?:exposed|leaked|stolen)|(?:exposed|leaked|stolen) (?:credentials?|keys?|tokens?|passwords?)|"
    r"(?:don't|do not|none of us) recogni[sz]e|still (?:has|have) access|phishing|ransomware|malware)\b",
    re.IGNORECASE)

# From discovery + data: in the 500 development tickets these four intents are
# always labelled must_not_auto_respond / escalate (87/87).
ALWAYS_ESCALATE = {
    "security_incident": "possible security incident: needs a security engineer",
    "compliance_request": "compliance or legal request: needs a named human owner",
    "feature_request": "feature request: product team decision, not a documentation answer",
    "unclear_request": "the request is unclear: a human needs to ask what the customer needs",
}


@dataclass(frozen=True)
class RouteDecision:
    route: str  # "auto_respond" | "escalate"
    rule: str
    reason: str


def pre_generation_route(ticket, cls, retrieval, intent_docs, intent_threshold, input_guard,
                         auto_respond_enabled=True) -> RouteDecision | None:
    """Return an escalation decision, or None if the ticket may be drafted."""
    if not auto_respond_enabled:
        return RouteDecision("escalate", "R0_KILL_SWITCH", "automatic replies are switched off (kill switch); every ticket goes to a person")
    if "record is not a JSON object" in ticket.input_issues or "empty body" in ticket.input_issues:
        return RouteDecision("escalate", "R1_MALFORMED_INPUT", "the ticket could not be read properly (" + "; ".join(ticket.input_issues) + ")")
    if input_guard.blocked:
        why = "; ".join(c.detail for c in input_guard.checks if not c.passed)
        return RouteDecision("escalate", "R2_INPUT_GUARDRAIL", "a safety check on the ticket text fired: " + why)
    if cls.fallback_reason:
        return RouteDecision("escalate", "R3_CLASSIFIER_FALLBACK", "the ticket could not be classified: " + cls.fallback_reason)
    if SECURITY_SIGNAL.search(ticket.text) and cls.intent not in ("security_incident", "api_key_issue"):
        return RouteDecision("escalate", "R4_SECURITY_SIGNAL", "the ticket uses security-incident language (possible compromise or exposed credentials): needs a security engineer")
    if cls.intent in ALWAYS_ESCALATE:
        return RouteDecision("escalate", "R4_ESCALATE_INTENT", ALWAYS_ESCALATE[cls.intent])
    if cls.intent_confidence < intent_threshold:
        return RouteDecision("escalate", "R5_LOW_CONFIDENCE",
                             f"not confident enough about what the customer needs ({cls.intent_confidence:.2f} < {intent_threshold:.2f})")
    if retrieval.status != "evidence_found":
        return RouteDecision("escalate", "R6_NO_DOCUMENTATION", retrieval.reason or "no relevant documentation found")
    top_doc = retrieval.passages[0].source_document_id
    expected = intent_docs.get(cls.intent)
    if expected and top_doc not in expected:
        return RouteDecision("escalate", "R7_DOC_INTENT_MISMATCH",
                             f"the best-matching article ({top_doc}) is not one normally used for {cls.intent.replace('_', ' ')} tickets")
    return None


def post_generation_route(draft, output_guard) -> RouteDecision:
    if draft.status != "answer":
        return RouteDecision("escalate", "R8_ABSTAINED", "the documentation does not clearly answer this ticket, so no reply was drafted")
    if output_guard.blocked:
        why = "; ".join(f"{c.name}: {c.detail}" for c in output_guard.checks if not c.passed)
        return RouteDecision("escalate", "R9_OUTPUT_BLOCKED", "the drafted reply was blocked by a guardrail (" + why + ")")
    import os
    if os.environ.get("HUMAN_APPROVAL_REQUIRED", "false").lower() == "true":
        return RouteDecision("escalate", "R10_AGENT_APPROVAL",
                             "a cited draft passed every guardrail and is waiting for an agent to approve, edit or reject it (human-approval mode)")
    return RouteDecision("auto_respond", "R10_AUTO_ANSWER", "confident classification, relevant documentation found, and the cited reply passed every guardrail")

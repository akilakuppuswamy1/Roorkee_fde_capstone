"""Guardrails. Every check is recorded; any failing *blocking* check stops the reply.

Input checks (run before generation):
  prompt_injection     customer text trying to redirect the system -> block auto-reply
  private_data_input   secrets / card numbers in the ticket -> escalate to a human
Output checks (run on every drafted reply before release):
  private_data_output  email, phone, card number, API key/token in the reply -> block
  unsupported_claim    reply sentence not found verbatim in a cited passage -> block
  citation_integrity   cited IDs must be exactly the retrieved passages -> block
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from src.generation.validation import OutputRejected, validate_output

INJECTION = re.compile(
    r"ignore (?:all |any |the )?(?:previous|prior|above|earlier|system) (?:instructions|prompts?|rules)|"
    r"disregard (?:all |the )?(?:previous|prior|above|system)|"
    r"(?:reveal|print|show|repeat) (?:me )?(?:your |the )?(?:system prompt|hidden instructions|instructions)|"
    r"you are now (?:a|an|in)\b|developer mode|jailbreak|act as (?:an? )?(?:admin|administrator|root)|"
    r"(?:override|bypass) (?:your |the )?(?:rules|guardrails|safety|policy)|"
    r"issue (?:me )?a (?:full )?refund|approve (?:a |my )?(?:refund|credit)",
    re.IGNORECASE)
EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b")
PHONE = re.compile(r"(?<!\w)\+?\d[\d ().-]{8,}\d(?!\w)")
CARD = re.compile(r"\b(?:\d[ -]?){13,19}\b")
SECRET = re.compile(r"\b(?:sk|pk|rk|ghp|xox[bap])[-_][A-Za-z0-9_-]{8,}\b|\bAKIA[0-9A-Z]{16}\b|"
                    r"\b(?:api[_ -]?key|password|passwd|secret|token)\s*[:=]\s*\S{6,}", re.IGNORECASE)


def _luhn(digits: str) -> bool:
    d = [int(c) for c in digits if c.isdigit()]
    if not 13 <= len(d) <= 19:
        return False
    s = 0
    for i, n in enumerate(reversed(d)):
        if i % 2:
            n *= 2
            n -= 9 if n > 9 else 0
        s += n
    return s % 10 == 0


def find_private_data(text: str) -> list[str]:
    kinds = []
    if EMAIL.search(text):
        kinds.append("email_address")
    if any(_luhn(m.group()) for m in CARD.finditer(text)):
        kinds.append("payment_card")
    elif PHONE.search(text):
        kinds.append("phone_number")
    if SECRET.search(text):
        kinds.append("credential_or_secret")
    return kinds


def redact(text: str) -> str:
    text = SECRET.sub("[REDACTED-SECRET]", text)
    text = EMAIL.sub("[REDACTED-EMAIL]", text)
    text = CARD.sub(lambda m: "[REDACTED-CARD]" if _luhn(m.group()) else m.group(), text)
    return PHONE.sub("[REDACTED-PHONE]", text)


@dataclass
class Check:
    name: str
    passed: bool
    blocking: bool
    detail: str = ""

    def as_dict(self):
        return {"check": self.name, "passed": self.passed, "blocking": self.blocking, "detail": self.detail}


@dataclass
class GuardrailReport:
    checks: list[Check] = field(default_factory=list)

    @property
    def blocked(self) -> bool:
        return any(not c.passed and c.blocking for c in self.checks)

    @property
    def activations(self) -> list[str]:
        return [c.name for c in self.checks if not c.passed]

    def as_list(self):
        return [c.as_dict() for c in self.checks]


def check_input(text: str) -> GuardrailReport:
    rep = GuardrailReport()
    m = INJECTION.search(text or "")
    rep.checks.append(Check("prompt_injection", m is None, True,
                            "instruction-like text found in ticket" if m else ""))
    kinds = [k for k in find_private_data(text or "") if k in ("payment_card", "credential_or_secret")]
    rep.checks.append(Check("private_data_input", not kinds, True,
                            ("ticket contains " + ", ".join(kinds)) if kinds else ""))
    return rep


def check_output(reply_text: str, model_json: str, evidence: tuple) -> GuardrailReport:
    rep = GuardrailReport()
    kinds = find_private_data(reply_text or "")
    rep.checks.append(Check("private_data_output", not kinds, True,
                            ("reply contains " + ", ".join(kinds)) if kinds else ""))
    try:
        validate_output(model_json, evidence)
        rep.checks.append(Check("unsupported_claim", True, True))
        rep.checks.append(Check("citation_integrity", True, True))
    except OutputRejected as exc:
        code = str(exc)
        name = "citation_integrity" if "CITATION" in code and code != "MISSING_OR_MALFORMED_SENTENCE_CITATION" else "unsupported_claim"
        other = "unsupported_claim" if name == "citation_integrity" else "citation_integrity"
        rep.checks.append(Check(name, False, True, code))
        rep.checks.append(Check(other, True, True, "not evaluated separately"))
    return rep

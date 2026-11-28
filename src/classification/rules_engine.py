from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True)
class Rule:
    rule_id: str
    label: str
    pattern: str
    strength: float
    evidence: str
    flags: tuple[str, ...] = ()


NEGATION_PREFIX = re.compile(
    r"\b(?:not|never|no longer|isn't|isn['’]t|aren['’]t|aren't|doesn't|"
    r"doesn['’]t|didn't|didn['’]t|without|no)\b",
    re.IGNORECASE,
)


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip()).lower()


def context_matches(text: str, pattern: str) -> list[str]:
    """Return matching contextual snippets; reject matches explicitly negated nearby."""
    regex = re.compile(pattern, re.IGNORECASE)
    matches: list[str] = []
    for match in regex.finditer(text):
        start = max(0, match.start() - 40)
        prefix = text[start:match.start()]
        following = text[match.end():min(len(text), match.end() + 25)]
        if NEGATION_PREFIX.search(prefix) or NEGATION_PREFIX.search(following):
            continue
        snippet = text[max(0, match.start() - 20):min(len(text), match.end() + 20)]
        matches.append(re.sub(r"\s+", " ", snippet).strip())
    return matches


def apply_rules(text: str, rules: Iterable[Rule]) -> tuple[list[Rule], list[str]]:
    fired: list[Rule] = []
    evidence: list[str] = []
    for rule in rules:
        snippets = context_matches(text, rule.pattern)
        if snippets:
            fired.append(rule)
            evidence.extend(f"{rule.rule_id}: {rule.evidence} ({snippet})" for snippet in snippets)
    return fired, evidence


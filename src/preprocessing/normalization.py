from __future__ import annotations

import copy
from typing import Any

from .text_cleaning import basic_normalize


FIELD_ALIASES = {
    "ticket_id": ("ticket_id", "ticketId", "id", "identifier", "case_id"),
    "subject": ("subject", "title", "summary"),
    "description": ("description", "details", "body", "message"),
    "customer": ("customer", "customer_name", "customerName"),
    "channel": ("channel", "contact_channel", "source"),
    "intent": ("intent", "category", "issue_type"),
    "urgency": ("urgency", "priority", "severity"),
    "customer_tier": ("customer_tier", "tier", "account_tier"),
    "region": ("region", "country", "locale_region"),
    "language_fluency": ("language_fluency", "fluency", "language"),
    "resolution": ("resolution", "resolution_text"),
    "historical_outcome": ("historical_outcome", "outcome", "previous_outcome"),
}


def _first_value(record: dict[str, Any], names: tuple[str, ...]) -> Any:
    for name in names:
        if name in record:
            return record[name]
    return None


def normalize_ticket(record: Any) -> dict[str, Any]:
    if not isinstance(record, dict):
        raise TypeError("Ticket record must be a mapping.")

    original = copy.deepcopy(record)
    normalized: dict[str, Any] = {}
    issues: list[dict[str, Any]] = []

    for field, aliases in FIELD_ALIASES.items():
        value = _first_value(record, aliases)
        if value is None:
            normalized[field] = None
            continue
        if isinstance(value, str):
            cleaned = basic_normalize(value)
            normalized[field] = cleaned or None
            if not cleaned:
                issues.append({"code": "empty_normalized_field", "field": field})
        elif field in {"subject", "description", "customer", "channel", "intent",
                       "urgency", "customer_tier", "region", "language_fluency",
                       "resolution", "historical_outcome"}:
            normalized[field] = value
            issues.append({"code": "unexpected_field_type", "field": field,
                           "expected": "string", "actual": type(value).__name__})
        else:
            normalized[field] = value

    known = {alias for aliases in FIELD_ALIASES.values() for alias in aliases}
    unknown = sorted(str(key) for key in record if str(key) not in known)
    if unknown:
        issues.append({"code": "unknown_fields_preserved", "fields": unknown})

    return {
        "normalized": normalized,
        "unknown_fields": {key: record[key] for key in record if str(key) not in known},
        "normalization_issues": issues,
        "_original_record": original,
    }

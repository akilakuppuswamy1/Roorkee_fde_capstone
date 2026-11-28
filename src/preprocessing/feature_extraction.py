from __future__ import annotations

import re
from typing import Any


URL_PATTERN = re.compile(r"https?://[^\s]+", re.IGNORECASE)
ERROR_PATTERN = re.compile(
    r"\b(?:error|exception|failed|failure|traceback|errno|status(?: code)? \d{3})\b",
    re.IGNORECASE,
)
TECH_PATTERN = re.compile(
    r"(?:https?://|[A-Za-z]:\\|/[A-Za-z][A-Za-z0-9._/-]*|"
    r"\b(?:[A-Za-z][A-Za-z0-9_-]*[_-]\d+|v?\d+\.\d+(?:\.\d+)*)\b)"
)


def prepare_features(normalized_result: dict[str, Any]) -> dict[str, Any]:
    normalized = normalized_result["normalized"]
    subject_value = normalized.get("subject")
    description_value = normalized.get("description")
    subject = subject_value if isinstance(subject_value, str) else (
        "" if subject_value is None else str(subject_value)
    )
    description = description_value if isinstance(description_value, str) else (
        "" if description_value is None else str(description_value)
    )
    text = subject if not description else (subject + "\n" + description)
    text = text if isinstance(text, str) else str(text)

    channel = normalized.get("channel")
    tier = normalized.get("customer_tier")
    return {
        "normalized_ticket_text": text,
        "subject": subject,
        "description": description,
        "text_length": len(text),
        "word_count": len(text.split()),
        "has_url": bool(URL_PATTERN.search(text)),
        "has_error_indicator": bool(ERROR_PATTERN.search(text)),
        "has_technical_identifier": bool(TECH_PATTERN.search(text)),
        "channel_normalized": channel.strip().lower().replace(" ", "_")
        if isinstance(channel, str) and channel.strip() else None,
        "customer_tier_normalized": tier.strip().lower().replace(" ", "_")
        if isinstance(tier, str) and tier.strip() else None,
    }

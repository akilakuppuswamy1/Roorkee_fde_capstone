from __future__ import annotations

from typing import Any

from .feature_extraction import prepare_features
from .normalization import normalize_ticket
from .text_cleaning import safe_text_cleanup


def preprocess_ticket(record: Any) -> dict[str, Any]:
    if not isinstance(record, dict):
        raise TypeError("Ticket record must be a mapping.")

    normalized_result = normalize_ticket(record)
    subject = safe_text_cleanup(normalized_result["normalized"].get("subject"))
    description = safe_text_cleanup(normalized_result["normalized"].get("description"))
    normalized_result["normalized"]["subject"] = subject or None
    normalized_result["normalized"]["description"] = description or None
    features = prepare_features(normalized_result)
    return {
        "normalized": normalized_result["normalized"],
        "unknown_fields": normalized_result["unknown_fields"],
        "normalization_issues": normalized_result["normalization_issues"],
        "features": features,
        "original_record": normalized_result["_original_record"],
        "_traceability": {"original_preserved": True},
    }

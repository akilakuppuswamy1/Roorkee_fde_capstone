from __future__ import annotations

from typing import Any, Iterable

from .data_quality import assess_data_quality
from .ticket_preprocessor import preprocess_ticket


def process_ticket(record: Any, record_index: int = 0) -> dict[str, Any]:
    try:
        processed = preprocess_ticket(record)
        return {"status": "processed", "record_index": record_index,
                "output": processed, "error": None}
    except Exception as exc:
        return {"status": "failed", "record_index": record_index,
                "output": None,
                "error": {"code": type(exc).__name__, "message": str(exc)}}


def process_tickets(records: Iterable[Any] | Any) -> dict[str, Any]:
    if not isinstance(records, list):
        quality = {"record_count": 0, "findings": [{
            "severity": "ERROR", "code": "invalid_input_structure",
            "message": "Expected a list of ticket records.",
            "record_index": None, "record_id": None,
        }], "severity_counts": {"ERROR": 1, "WARNING": 0, "INFO": 0}}
        return {"processed": [], "errors": quality["findings"],
                "statistics": {"input_count": 0, "processed_count": 0,
                               "failed_count": 0}, "quality": quality,
                "source_status": "UNVERIFIED_SCHEMA_INDEPENDENT"}

    results = [process_ticket(record, index) for index, record in enumerate(records)]
    processed = [result["output"] for result in results if result["status"] == "processed"]
    failures = [result for result in results if result["status"] == "failed"]
    quality = assess_data_quality(records)
    return {
        "processed": processed,
        "errors": [{"record_index": item["record_index"], **item["error"]}
                   for item in failures],
        "statistics": {"input_count": len(records),
                       "processed_count": len(processed),
                       "failed_count": len(failures)},
        "quality": quality,
        "source_status": "UNVERIFIED_SCHEMA_INDEPENDENT",
    }

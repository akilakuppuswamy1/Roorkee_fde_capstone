from __future__ import annotations

import hashlib
from typing import Any, Iterable


def _finding(severity: str, code: str, message: str, record_index: int | None = None,
             record_id: Any = None) -> dict[str, Any]:
    return {"severity": severity, "code": code, "message": message,
            "record_index": record_index, "record_id": record_id}


def assess_data_quality(records: Iterable[Any], *,
                        max_text_length: int = 50_000) -> dict[str, Any]:
    items = list(records)
    findings: list[dict[str, Any]] = []
    seen_ids: dict[str, int] = {}
    seen_content: dict[str, int] = {}

    if not items:
        findings.append(_finding("INFO", "empty_dataset", "No ticket records were supplied."))

    for index, record in enumerate(items):
        record_id = record.get("id") or record.get("ticket_id") or record.get("ticketId") \
            if isinstance(record, dict) else None

        if not isinstance(record, dict):
            findings.append(_finding("ERROR", "invalid_record_structure",
                                     "Record must be a JSON object.", index, record_id))
            continue

        identifier = record_id
        if identifier is None or (isinstance(identifier, str) and not identifier.strip()):
            findings.append(_finding("ERROR", "missing_identifier",
                                     "Ticket identifier is missing.", index))
        elif not isinstance(identifier, (str, int, float)) or isinstance(identifier, bool):
            findings.append(_finding("ERROR", "unexpected_identifier_type",
                                     "Ticket identifier has an unexpected type.", index,
                                     str(identifier)))
        else:
            key = str(identifier)
            if key in seen_ids:
                findings.append(_finding("ERROR", "duplicate_identifier",
                                         "Ticket identifier duplicates an earlier record.",
                                         index, identifier))
            else:
                seen_ids[key] = index

        subject = record.get("subject") or record.get("title") or record.get("summary")
        description = record.get("description") or record.get("details") or \
            record.get("body") or record.get("message")
        channel = record.get("channel")
        subject_missing = (
            subject is None
            or (isinstance(subject, str) and not subject.strip())
        )
        if subject_missing and str(channel).lower() != "chat":
            findings.append(_finding("WARNING", "missing_subject",
                                     "Ticket subject is missing.", index, identifier))
        if description is None or (isinstance(description, str) and not description.strip()):
            findings.append(_finding("WARNING", "missing_description",
                                     "Ticket description is missing.", index, identifier))

        for field, value in record.items():
            if not isinstance(value, (str, int, float, bool, type(None), list, dict)):
                findings.append(_finding("ERROR", "unexpected_type",
                                         "Field has an unsupported value type.",
                                         index, identifier))
            if isinstance(value, str):
                if len(value) > max_text_length:
                    findings.append(_finding("WARNING", "excessively_long_content",
                                             f"Field '{field}' exceeds {max_text_length} characters.",
                                             index, identifier))
                if value != value.strip() or "  " in value or "\t" in value:
                    findings.append(_finding("INFO", "suspicious_whitespace",
                                             f"Field '{field}' contains leading, trailing, "
                                             "tab, or repeated whitespace.",
                                             index, identifier))
                try:
                    value.encode("utf-8")
                except UnicodeEncodeError:
                    findings.append(_finding("ERROR", "invalid_encoding",
                                             f"Field '{field}' cannot be encoded as UTF-8.",
                                             index, identifier))

        subject_text = subject if isinstance(subject, str) else ""
        description_text = description if isinstance(description, str) else ""
        canonical = f"{subject_text.strip().lower()}\n{description_text.strip().lower()}"
        digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        if canonical.strip("\\n") and digest in seen_content:
            findings.append(_finding("WARNING", "duplicate_content",
                                     "Ticket text duplicates an earlier record.",
                                     index, identifier))
        else:
            seen_content[digest] = index

    severity_counts = {"ERROR": 0, "WARNING": 0, "INFO": 0}
    for finding in findings:
        severity_counts[finding["severity"]] += 1
    return {"record_count": len(items), "findings": findings,
            "severity_counts": severity_counts}

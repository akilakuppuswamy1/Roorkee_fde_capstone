from __future__ import annotations

import json
import logging
from collections import Counter
from dataclasses import asdict, dataclass, field
from typing import Any

from pydantic import BaseModel, ValidationError

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ValidationIssue:
    code: str
    message: str
    record_index: int | None = None
    field: str | None = None


@dataclass
class ValidationReport:
    record_count: int
    valid_record_count: int = 0
    expected_record_count: int | None = None
    null_values_by_field: dict[str, int] = field(default_factory=dict)
    empty_values_by_field: dict[str, int] = field(default_factory=dict)
    duplicate_identifier_count: int = 0
    category_distributions: dict[str, dict[str, int]] = field(default_factory=dict)
    issues: list[ValidationIssue] = field(default_factory=list)

    @property
    def is_valid(self) -> bool:
        return not self.issues

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["is_valid"] = self.is_valid
        return result


def _walk_values(value: Any, prefix: str = ""):
    if isinstance(value, dict):
        for key, nested in value.items():
            path = f"{prefix}.{key}" if prefix else str(key)
            yield from _walk_values(nested, path)
    elif isinstance(value, list):
        for index, nested in enumerate(value):
            yield from _walk_values(nested, f"{prefix}[{index}]")
    else:
        yield prefix, value


def validate_records(
    records: Any,
    record_model: type[BaseModel],
    *,
    expected_count: int | None = None,
    identifier_field: str | None = None,
    categorical_values: dict[str, set[str]] | None = None,
) -> ValidationReport:
    """Validate records against an explicitly supplied, dataset-derived schema."""
    if not isinstance(records, list):
        report = ValidationReport(record_count=0, expected_record_count=expected_count)
        report.issues.append(
            ValidationIssue(
                code="invalid_structure",
                message="Expected a list of records for schema validation.",
            )
        )
        logger.warning("Dataset validation failed: top-level value is not a list")
        return report

    report = ValidationReport(
        record_count=len(records), expected_record_count=expected_count
    )
    if expected_count is not None and len(records) != expected_count:
        report.issues.append(
            ValidationIssue(
                code="record_count_mismatch",
                message=f"Expected {expected_count} records; found {len(records)}.",
            )
        )

    identifiers: set[str] = set()
    category_counts: dict[str, Counter[str]] = {
        name: Counter() for name in (categorical_values or {})
    }

    for index, record in enumerate(records):
        if not isinstance(record, dict):
            report.issues.append(
                ValidationIssue(
                    code="invalid_record",
                    message="Record must be a JSON object.",
                    record_index=index,
                )
            )
            continue

        for field_path, value in _walk_values(record):
            if value is None:
                report.null_values_by_field[field_path] = (
                    report.null_values_by_field.get(field_path, 0) + 1
                )
            elif isinstance(value, str) and not value.strip():
                report.empty_values_by_field[field_path] = (
                    report.empty_values_by_field.get(field_path, 0) + 1
                )

        try:
            record_model.model_validate(record, strict=True)
        except ValidationError as exc:
            for error in exc.errors():
                location = ".".join(str(part) for part in error["loc"])
                report.issues.append(
                    ValidationIssue(
                        code=str(error["type"]),
                        message=str(error["msg"]),
                        record_index=index,
                        field=location or None,
                    )
                )
        else:
            report.valid_record_count += 1

        if identifier_field is not None and identifier_field in record:
            identifier = record[identifier_field]
            if identifier is not None:
                key = json.dumps(identifier, sort_keys=True, ensure_ascii=False)
                if key in identifiers:
                    report.duplicate_identifier_count += 1
                    report.issues.append(
                        ValidationIssue(
                            code="duplicate_identifier",
                            message=f"Identifier field '{identifier_field}' is not unique.",
                            record_index=index,
                            field=identifier_field,
                        )
                    )
                else:
                    identifiers.add(key)

        for name, allowed in (categorical_values or {}).items():
            value = record.get(name)
            if isinstance(value, str) and value.strip():
                category_counts[name][value] += 1
                if value not in allowed:
                    report.issues.append(
                        ValidationIssue(
                            code="unexpected_category",
                            message=f"Unexpected value for categorical field '{name}'.",
                            record_index=index,
                            field=name,
                        )
                    )

    report.category_distributions = {
        name: dict(sorted(counts.items()))
        for name, counts in category_counts.items()
    }
    logger.info(
        "Dataset validation finished: records=%d valid=%d issues=%d",
        report.record_count,
        report.valid_record_count,
        len(report.issues),
    )
    return report

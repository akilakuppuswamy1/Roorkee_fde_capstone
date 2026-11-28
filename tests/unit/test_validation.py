from pydantic import BaseModel, ConfigDict

from src.ingestion.validation import validate_records


class ExampleRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    record_id: int
    category: str


def test_valid_records_and_category_distribution():
    report = validate_records(
        [{"record_id": 1, "category": "account"}, {"record_id": 2, "category": "billing"}],
        ExampleRecord,
        expected_count=2,
        identifier_field="record_id",
        categorical_values={"category": {"account", "billing"}},
    )

    assert report.is_valid
    assert report.valid_record_count == 2
    assert report.category_distributions == {
        "category": {"account": 1, "billing": 1}
    }


def test_missing_required_field_is_reported():
    report = validate_records([{"record_id": 1}], ExampleRecord)

    assert not report.is_valid
    assert any(issue.code == "missing" for issue in report.issues)


def test_invalid_field_type_is_reported():
    report = validate_records(
        [{"record_id": "not-an-integer", "category": "account"}], ExampleRecord
    )

    assert not report.is_valid
    assert any(issue.code == "int_type" for issue in report.issues)


def test_duplicate_identifier_is_reported():
    report = validate_records(
        [
            {"record_id": 1, "category": "account"},
            {"record_id": 1, "category": "billing"},
        ],
        ExampleRecord,
        identifier_field="record_id",
    )

    assert report.duplicate_identifier_count == 1
    assert any(issue.code == "duplicate_identifier" for issue in report.issues)


def test_null_empty_and_unexpected_category_values_are_reported():
    report = validate_records(
        [
            {"record_id": 1, "category": None},
            {"record_id": 2, "category": "unknown"},
            {"record_id": 3, "category": " "},
        ],
        ExampleRecord,
        categorical_values={"category": {"account", "billing"}},
    )

    assert report.null_values_by_field == {"category": 1}
    assert report.empty_values_by_field == {"category": 1}
    assert report.category_distributions == {"category": {"unknown": 1}}
    assert any(issue.code == "unexpected_category" for issue in report.issues)


def test_record_count_and_top_level_structure_are_validated():
    count_report = validate_records(
        [{"record_id": 1, "category": "account"}],
        ExampleRecord,
        expected_count=2,
    )
    shape_report = validate_records(
        {"records": [{"record_id": 1, "category": "account"}]}, ExampleRecord
    )

    assert any(issue.code == "record_count_mismatch" for issue in count_report.issues)
    assert any(issue.code == "invalid_structure" for issue in shape_report.issues)

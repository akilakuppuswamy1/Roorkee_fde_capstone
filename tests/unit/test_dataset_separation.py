import json

import pytest

from src.ingestion.loader import (
    DatasetPurpose,
    DatasetRole,
    load_dataset,
)


@pytest.mark.parametrize(
    ("role", "purpose", "filename", "data"),
    [
        (
            DatasetRole.DEVELOPMENT_TICKETS,
            DatasetPurpose.DEVELOPMENT,
            "development_tickets.json",
            [{"fixture": "development"}],
        ),
        (
            DatasetRole.VALIDATION_TICKETS,
            DatasetPurpose.VALIDATION,
            "validation_tickets.json",
            [{"fixture": "validation"}],
        ),
        (
            DatasetRole.DOCUMENTATION,
            DatasetPurpose.RETRIEVAL,
            "documentation.json",
            [{"fixture": "documentation"}],
        ),
        (
            DatasetRole.GROUND_TRUTH_RESPONSES,
            DatasetPurpose.EVALUATION,
            "ground_truth_responses.json",
            [{"fixture": "ground_truth"}],
        ),
    ],
)
def test_dataset_roles_load_only_their_registered_files_and_purpose(
    tmp_path, role, purpose, filename, data
):
    path = tmp_path / filename
    path.write_text(json.dumps(data), encoding="utf-8")

    loaded = load_dataset(tmp_path, role, purpose)

    assert loaded.role is role
    assert loaded.purpose is purpose
    assert loaded.path == path
    assert loaded.data == data


@pytest.mark.parametrize(
    ("role", "purpose"),
    [
        (DatasetRole.DEVELOPMENT_TICKETS, DatasetPurpose.VALIDATION),
        (DatasetRole.DEVELOPMENT_TICKETS, DatasetPurpose.EVALUATION),
        (DatasetRole.VALIDATION_TICKETS, DatasetPurpose.DEVELOPMENT),
        (DatasetRole.GROUND_TRUTH_RESPONSES, DatasetPurpose.DEVELOPMENT),
        (DatasetRole.GROUND_TRUTH_RESPONSES, DatasetPurpose.RETRIEVAL),
    ],
)
def test_dataset_role_cannot_be_loaded_for_an_incompatible_purpose(
    tmp_path, role, purpose
):
    with pytest.raises(ValueError, match="cannot be used"):
        load_dataset(tmp_path, role, purpose)

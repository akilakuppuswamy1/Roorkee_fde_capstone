import json

import pytest

from src.ingestion.loader import DatasetLoadError, load_json


def test_loads_valid_json_without_changing_structure(tmp_path):
    payload = [{"sample": 1}, {"sample": 2}]
    path = tmp_path / "dataset.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    assert load_json(path) == payload


def test_missing_file_has_actionable_error(tmp_path):
    with pytest.raises(DatasetLoadError, match="Dataset file not found"):
        load_json(tmp_path / "missing.json")


def test_malformed_json_reports_location_without_echoing_content(tmp_path):
    path = tmp_path / "malformed.json"
    path.write_text('{"private": "do-not-log",}', encoding="utf-8")

    with pytest.raises(DatasetLoadError, match=r"line 1, column") as error:
        load_json(path)

    assert "do-not-log" not in str(error.value)


def test_loader_preserves_unexpected_json_structure(tmp_path):
    payload = {"items": [{"sample": 1}]}
    path = tmp_path / "wrapped.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    assert load_json(path) == payload

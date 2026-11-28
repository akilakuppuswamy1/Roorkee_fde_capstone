import json
from pathlib import Path

import pytest

from src.evaluation.harness import (
    ROOT,
    EvaluationConfig,
    main,
    resolve_project_path,
)


def test_help_is_available():
    with pytest.raises(SystemExit) as exc:
        main(["--help"])
    assert exc.value.code == 0


def test_relative_paths_resolve_from_project_root(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    assert resolve_project_path("data/raw/development_tickets.json") == (
        ROOT / "data/raw/development_tickets.json"
    ).resolve()
    assert resolve_project_path(tmp_path / "results").resolve() == (
        tmp_path / "results"
    ).resolve()


def test_missing_dataset_returns_clear_error(tmp_path):
    missing = tmp_path / "missing.json"
    exit_status = main([
        "--input", str(missing),
        "--documentation", str(missing),
        "--dataset-role", "external",
        "--output", str(tmp_path / "missing-output"),
        "--run-id", "missing-dataset",
    ])
    assert exit_status == 1


def test_config_missing_returns_clear_error(tmp_path):
    exit_status = main([
        "--config", str(tmp_path / "missing-config.json"),
        "--output", str(tmp_path / "config-output"),
    ])
    assert exit_status == 1


def test_synthetic_cli_creates_output_contract(tmp_path):
    output = tmp_path / "synthetic-output"
    exit_status = main([
        "--synthetic",
        "--output", str(output),
        "--run-id", "synthetic-portability",
    ])
    assert exit_status == 0
    run = output / "synthetic-portability"
    assert run.is_dir()
    for name in (
        "run_metadata.json",
        "dataset_integrity.json",
        "results.jsonl",
        "per_ticket.csv",
        "metrics.json",
        "deterministic_payload.json",
        "summary.md",
        "decisions.jsonl",
        "decision_reconciliation.json",
    ):
        assert (run / name).is_file()

    metadata = json.loads((run / "run_metadata.json").read_text(encoding="utf-8"))
    assert metadata["hidden_set_run"].startswith("NOT RUN")
    assert metadata["exit_status"] == 0


def test_synthetic_reproducible_payload(tmp_path):
    output = tmp_path / "repeat-output"
    first_status = main([
        "--synthetic",
        "--output", str(output),
        "--run-id", "repeat-one",
    ])
    second_status = main([
        "--synthetic",
        "--output", str(output),
        "--run-id", "repeat-two",
    ])
    assert first_status == 0
    assert second_status == 0
    first = json.loads(
        (output / "repeat-one" / "deterministic_payload.json").read_text(encoding="utf-8")
    )
    second = json.loads(
        (output / "repeat-two" / "deterministic_payload.json").read_text(encoding="utf-8")
    )
    assert first == second


def test_output_inside_protected_directory_is_rejected(tmp_path):
    config = EvaluationConfig(
        dataset_role="synthetic",
        output=str(ROOT / "src" / "evaluation-output"),
        mode="offline-mock-scenarios",
    )
    with pytest.raises(ValueError):
        config.validate()

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


class DatasetLoadError(Exception):
    """Raised when a dataset cannot be read or parsed."""


class DatasetRole(str, Enum):
    DEVELOPMENT_TICKETS = "development_tickets"
    VALIDATION_TICKETS = "validation_tickets"
    DOCUMENTATION = "documentation"
    GROUND_TRUTH_RESPONSES = "ground_truth_responses"


class DatasetPurpose(str, Enum):
    DEVELOPMENT = "development"
    RETRIEVAL = "retrieval"
    VALIDATION = "validation"
    EVALUATION = "evaluation"


_ALLOWED_PURPOSES = {
    DatasetRole.DEVELOPMENT_TICKETS: {DatasetPurpose.DEVELOPMENT},
    DatasetRole.VALIDATION_TICKETS: {DatasetPurpose.VALIDATION},
    DatasetRole.DOCUMENTATION: {DatasetPurpose.RETRIEVAL},
    DatasetRole.GROUND_TRUTH_RESPONSES: {DatasetPurpose.EVALUATION},
}

_ROLE_FILENAMES = {
    DatasetRole.DEVELOPMENT_TICKETS: "development_tickets.json",
    DatasetRole.VALIDATION_TICKETS: "validation_tickets.json",
    DatasetRole.DOCUMENTATION: "documentation.json",
    DatasetRole.GROUND_TRUTH_RESPONSES: "ground_truth_responses.json",
}


@dataclass(frozen=True)
class LoadedDataset:
    role: DatasetRole
    purpose: DatasetPurpose
    path: Path
    data: Any


def load_json(path: str | Path) -> Any:
    """Load JSON without changing its shape or silently dropping records."""
    source = Path(path)
    try:
        with source.open("r", encoding="utf-8") as file:
            data = json.load(file)
    except FileNotFoundError as exc:
        logger.error("Dataset file not found: %s", source.name)
        raise DatasetLoadError(f"Dataset file not found: {source}") from exc
    except json.JSONDecodeError as exc:
        logger.error(
            "Malformed JSON in %s at line %d, column %d",
            source.name,
            exc.lineno,
            exc.colno,
        )
        raise DatasetLoadError(
            f"Malformed JSON in {source} at line {exc.lineno}, "
            f"column {exc.colno}: {exc.msg}"
        ) from exc
    except UnicodeDecodeError as exc:
        logger.error("Dataset %s is not valid UTF-8", source.name)
        raise DatasetLoadError(
            f"Dataset {source} is not valid UTF-8 at byte {exc.start}."
        ) from exc
    except OSError as exc:
        logger.error("Unable to read dataset %s (%s)", source.name, type(exc).__name__)
        raise DatasetLoadError(
            f"Unable to read dataset {source}: {type(exc).__name__}"
        ) from exc

    logger.info("Loaded JSON dataset file %s", source.name)
    return data


def load_dataset(
    data_dir: str | Path,
    role: DatasetRole,
    purpose: DatasetPurpose,
) -> LoadedDataset:
    """Load one dataset only for its explicitly permitted project purpose."""
    if purpose not in _ALLOWED_PURPOSES[role]:
        raise ValueError(
            f"Dataset role '{role.value}' cannot be used for "
            f"'{purpose.value}' purpose."
        )

    source = Path(data_dir) / _ROLE_FILENAMES[role]
    data = load_json(source)
    return LoadedDataset(role=role, purpose=purpose, path=source, data=data)

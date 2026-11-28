from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    data_dir: Path
    report_dir: Path
    log_level: str


def get_settings() -> Settings:
    return Settings(
        data_dir=Path(os.environ.get("CLOUDSERVE_DATA_DIR", "data/raw")),
        report_dir=Path(os.environ.get("CLOUDSERVE_REPORT_DIR", "outputs/reports")),
        log_level=os.environ.get("LOG_LEVEL", "INFO"),
    )

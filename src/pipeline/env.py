"""Load KEY=VALUE pairs from a .env file into os.environ (no third-party dependency).

Existing environment variables win, so CI or a shell export overrides .env.
"""
import os
from pathlib import Path


def load_dotenv(path: Path | None = None) -> None:
    path = path or Path(__file__).resolve().parents[2] / ".env"
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key, value = key.strip(), value.strip().strip('"').strip("'")
        if key and value and key not in os.environ:
            os.environ[key] = value

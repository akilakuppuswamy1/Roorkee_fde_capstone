"""Run development-only retrieval threshold calibration and write the record.

Usage (from the workspace root):
    python scripts/stage_5_4_slice_2_calibrate.py [--data-dir data/raw] [--out DIR]

Reads only development_tickets.json and documentation.json. Does not edit
source code: the operator copies the reported threshold into
src/retrieval/threshold.py once, then re-runs the tests.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.retrieval.calibration import calibrate_from_directory  # noqa: E402

RETRIEVER_FILES = ("bm25.py", "corpus.py", "retriever.py", "contracts.py", "calibration.py")


def retriever_code_hash() -> dict:
    files = {
        n: hashlib.sha256((ROOT / "src" / "retrieval" / n).read_bytes()).hexdigest()
        for n in RETRIEVER_FILES
    }
    combined = hashlib.sha256("".join(files[n] for n in RETRIEVER_FILES).encode()).hexdigest()
    return {"files": files, "combined_sha256": combined}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(ROOT / "data" / "raw"))
    ap.add_argument(
        "--out",
        default=str(ROOT / "outputs" / "reports" / "stage_5_4_slice_2_retrieval"),
    )
    args = ap.parse_args()

    result = calibrate_from_directory(args.data_dir)
    record = {
        "record_type": "retrieval_threshold_calibration",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "data_used": ["development_tickets.json", "documentation.json"],
        "data_not_used": ["validation_tickets.json", "ground_truth_responses.json"],
        "retriever_code": retriever_code_hash(),
        "result": result.to_dict(),
    }
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "calibration_record.json"
    path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(record["result"], indent=2, sort_keys=True))
    print(f"\nWrote {path}")
    return 0 if result.status == "CALIBRATED" else 2


if __name__ == "__main__":
    raise SystemExit(main())

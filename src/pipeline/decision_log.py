"""Persistent decision log: append-only JSONL plus a SQLite table with the same rows.

Written for *every* ticket (answered, escalated, blocked or failed) so the log
always reconciles against tickets processed. Ticket text is never stored raw:
only a redacted excerpt and a hash.
"""
from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path

FIELDS = ["decision_id", "run_id", "timestamp", "ticket_id", "channel", "route", "rule", "reason",
          "intent", "intent_confidence", "urgency", "urgency_confidence", "alternatives",
          "intent_threshold", "retrieval_status", "retrieval_threshold", "evidence",
          "citations", "generation_mode", "model", "prompt_version", "provider_error",
          "guardrail_checks", "guardrail_activations", "blocked", "private_data_detected",
          "kill_switch", "latency_ms", "text_sha256", "redacted_excerpt", "escalation_package"]


class DecisionLog:
    def __init__(self, directory: Path):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        self.jsonl_path = directory / "decisions.jsonl"
        self.db_path = directory / "decisions.sqlite"
        self._lock = threading.Lock()
        self._db = sqlite3.connect(self.db_path, check_same_thread=False)
        self._db.execute("CREATE TABLE IF NOT EXISTS decisions (" +
                         ", ".join(f"{f} TEXT" for f in FIELDS) + ")")
        self._db.commit()
        self.count = 0

    def write(self, record: dict) -> None:
        row = {f: record.get(f) for f in FIELDS}
        with self._lock:
            with self.jsonl_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
                fh.flush()
            self._db.execute(f"INSERT INTO decisions VALUES ({','.join('?' * len(FIELDS))})",
                             [v if isinstance(v, str) or v is None else json.dumps(v) for v in row.values()])
            self._db.commit()
            self.count += 1

    def close(self):
        with self._lock:
            self._db.close()

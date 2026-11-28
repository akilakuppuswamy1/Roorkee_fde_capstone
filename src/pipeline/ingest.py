"""Channel-agnostic ingestion: any of the four channels -> one NormalisedTicket.

Never raises on bad input. Missing fields, odd encodings, empty bodies and
non-object records become a ticket with ``input_issues`` so routing can
escalate it with a readable reason instead of crashing the run.
"""
from __future__ import annotations

import hashlib
import unicodedata
from dataclasses import dataclass, field
from typing import Any

CHANNEL_ALIASES = {
    "email": "email", "e-mail": "email", "mail": "email",
    "chat": "chat", "live_chat": "chat", "livechat": "chat", "live chat": "chat",
    "docs_comment": "docs_comment", "docs": "docs_comment", "documentation_comment": "docs_comment",
    "doc_comment": "docs_comment", "documentation": "docs_comment",
    "forum": "forum", "community": "forum", "community_forum": "forum",
}
BODY_KEYS = ("body", "message", "text", "content", "comment", "description")
SUBJECT_KEYS = ("subject", "title", "thread_title")
MAX_CHARS = 20_000


def _clean(value: Any) -> str:
    if value is None:
        return ""
    if not isinstance(value, str):
        value = str(value)
    value = unicodedata.normalize("NFKC", value)
    # drop control characters except newline/tab; collapse runs of whitespace
    value = "".join(ch for ch in value if ch in "\n\t" or unicodedata.category(ch)[0] != "C")
    value = "\n".join(" ".join(line.split()) for line in value.splitlines())
    return value.strip()[:MAX_CHARS]


@dataclass
class NormalisedTicket:
    ticket_id: str
    channel: str
    subject: str
    body: str
    original_channel: Any
    original_text: str
    received_at: str | None
    customer: dict = field(default_factory=dict)
    labels: dict | None = None
    history: dict | None = None
    input_issues: list[str] = field(default_factory=list)

    @property
    def text(self) -> str:
        return (self.subject + "\n" + self.body).strip()


def normalise(record: Any, position: int = 0) -> NormalisedTicket:
    issues: list[str] = []
    if not isinstance(record, dict):
        digest = hashlib.sha256(repr(record).encode("utf-8", "replace")).hexdigest()[:10]
        return NormalisedTicket(f"MALFORMED-{position:05d}-{digest}", "unknown", "", "", None,
                                "", None, input_issues=["record is not a JSON object"])
    tid = _clean(record.get("ticket_id") or record.get("id"))
    if not tid:
        tid = f"NOID-{position:05d}"
        issues.append("missing ticket_id")
    raw_channel = record.get("channel") or record.get("source")
    channel = CHANNEL_ALIASES.get(_clean(raw_channel).lower(), "unknown")
    if channel == "unknown":
        issues.append(f"unrecognised channel {raw_channel!r}")
    subject = next((_clean(record[k]) for k in SUBJECT_KEYS if record.get(k)), "")
    body = next((_clean(record[k]) for k in BODY_KEYS if record.get(k)), "")
    if not body:
        issues.append("empty body")
    original = "\n".join(str(record.get(k)) for k in (*SUBJECT_KEYS, *BODY_KEYS) if record.get(k))
    customer = {k: record.get(k) for k in ("customer_id", "customer_tier", "customer_region",
                                           "language_fluency") if k in record}
    labels = record.get("labels") if isinstance(record.get("labels"), dict) else None
    history = record.get("history") if isinstance(record.get("history"), dict) else None
    received = record.get("received_at") if isinstance(record.get("received_at"), str) else None
    return NormalisedTicket(tid, channel, subject, body, raw_channel, original, received,
                            customer, labels, history, issues)

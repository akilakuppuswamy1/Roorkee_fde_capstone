"""Build one passage per documentation article, failing closed on bad data."""

from __future__ import annotations

import hashlib
from typing import Any, Sequence

from .contracts import Passage, Provenance

DEFAULT_SOURCE_NAME = "documentation.json"
CHUNK_SUFFIX = ":chunk:0001"


class CorpusError(ValueError):
    """Raised when the documentation corpus is malformed."""


def evidence_id_for(doc_id: str) -> str:
    """Deterministic evidence ID: a pure function of the document ID."""
    return f"{doc_id}{CHUNK_SUFFIX}"


def _require_text(record: dict, key: str, position: int) -> str:
    value = record.get(key)
    if not isinstance(value, str) or not value.strip():
        raise CorpusError(
            f"Document at position {position}: field '{key}' is missing, "
            "not a string, or empty."
        )
    return value


def _optional_text(record: dict, key: str, position: int) -> str | None:
    value = record.get(key)
    if value is None:
        return None
    if not isinstance(value, str):
        raise CorpusError(f"Document at position {position}: field '{key}' is not a string.")
    return value


def build_passages(
    documents: Sequence[Any], source_name: str = DEFAULT_SOURCE_NAME
) -> tuple[Passage, ...]:
    """Validate ``documents`` and return one passage per article, in source order.

    Required: ``doc_id`` and ``content`` (non-empty strings). ``title`` is
    optional (indexed when present). Duplicate ``doc_id`` values, non-object
    records and a non-list container are rejected; no record is silently
    skipped. An empty list is a valid (empty) corpus.
    """
    if isinstance(documents, (str, bytes, dict)) or not isinstance(documents, Sequence):
        raise CorpusError("Documentation corpus must be a list of document objects.")

    passages: list[Passage] = []
    seen: dict[str, int] = {}
    for position, record in enumerate(documents):
        if not isinstance(record, dict):
            raise CorpusError(f"Document at position {position} is not an object.")
        doc_id = _require_text(record, "doc_id", position).strip()
        content = _require_text(record, "content", position)
        title = _optional_text(record, "title", position) or ""
        category = _optional_text(record, "category", position)
        applies_to = _optional_text(record, "applies_to", position)
        related = record.get("related_docs", [])
        if not isinstance(related, list) or not all(isinstance(r, str) for r in related):
            raise CorpusError(
                f"Document at position {position}: 'related_docs' must be a list of strings."
            )
        if doc_id in seen:
            raise CorpusError(
                f"Duplicate doc_id '{doc_id}' at positions {seen[doc_id]} and {position}."
            )
        seen[doc_id] = position
        provenance = Provenance(
            source_name=source_name,
            source_document_id=doc_id,
            corpus_position=position,
            title=title,
            category=category,
            applies_to=applies_to,
            related_docs=tuple(related),
            content_sha256=hashlib.sha256(content.encode("utf-8")).hexdigest(),
            passage_index=1,
            passage_count=1,
        )
        passages.append(
            Passage(
                evidence_id=evidence_id_for(doc_id),
                source_document_id=doc_id,
                text=content,
                provenance=provenance,
            )
        )
    return tuple(passages)

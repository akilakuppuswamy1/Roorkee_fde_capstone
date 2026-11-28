"""Typed retrieval contracts (Stage 5.4 Slice 2).

All objects are frozen dataclasses so a result cannot be edited after it has
been produced. ``to_dict`` methods give plain, JSON-serialisable views; they
never drop provenance or truncate passage text.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Optional, Tuple


class RetrievalStatus(str, Enum):
    """Overall outcome of one retrieval call."""

    EVIDENCE_FOUND = "EVIDENCE_FOUND"
    # Matches the reason code frozen in the Slice 1 contract.
    NO_SUITABLE_RETRIEVAL_EVIDENCE = "NO_SUITABLE_RETRIEVAL_EVIDENCE"


class RetrievalReason(str, Enum):
    """Why a call produced no evidence (``NONE`` when evidence was found)."""

    NONE = "NONE"
    EMPTY_QUERY = "EMPTY_QUERY"
    NO_QUERY_TERMS = "NO_QUERY_TERMS"  # only stopwords / punctuation
    EMPTY_CORPUS = "EMPTY_CORPUS"
    NO_TERM_OVERLAP = "NO_TERM_OVERLAP"
    BELOW_THRESHOLD = "BELOW_THRESHOLD"
    THRESHOLD_NOT_CALIBRATED = "THRESHOLD_NOT_CALIBRATED"


class ThresholdDecision(str, Enum):
    """Per-candidate outcome of the relevance-threshold comparison."""

    QUALIFIED = "QUALIFIED"  # score >= threshold
    BELOW_THRESHOLD = "BELOW_THRESHOLD"  # score < threshold
    NOT_CALIBRATED = "NOT_CALIBRATED"  # no calibrated threshold: fail closed


@dataclass(frozen=True)
class Provenance:
    """Where a passage came from. Always present on every evidence item."""

    source_name: str  # e.g. "documentation.json"
    source_document_id: str
    corpus_position: int  # 0-based position in the source array
    title: str
    category: Optional[str]
    applies_to: Optional[str]
    related_docs: Tuple[str, ...]
    content_sha256: str
    passage_index: int  # 1-based; always 1 (one passage per article)
    passage_count: int  # passages produced from this article; always 1

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["related_docs"] = list(self.related_docs)
        return data


@dataclass(frozen=True)
class Passage:
    """One indexed passage (the whole article)."""

    evidence_id: str  # "<doc_id>:chunk:0001"
    source_document_id: str
    text: str  # full article content, never truncated
    provenance: Provenance

    def to_dict(self) -> dict[str, Any]:
        return {
            "evidence_id": self.evidence_id,
            "source_document_id": self.source_document_id,
            "passage_text": self.text,
            "provenance": self.provenance.to_dict(),
        }


@dataclass(frozen=True)
class RetrievalCandidate:
    """One ranked passage, with its threshold decision."""

    evidence_id: str
    source_document_id: Optional[str]
    rank: int  # 1-based, over all positively scored passages
    score: float  # raw BM25; not a probability
    passage_text: str
    provenance: Provenance
    threshold_decision: ThresholdDecision

    def to_dict(self) -> dict[str, Any]:
        return {
            "evidence_id": self.evidence_id,
            "source_document_id": self.source_document_id,
            "rank": self.rank,
            "score": self.score,
            "passage_text": self.passage_text,
            "provenance": self.provenance.to_dict(),
            "threshold_decision": self.threshold_decision.value,
        }


@dataclass(frozen=True)
class RetrievalResult:
    """Result of one retrieval call.

    ``evidence`` holds the qualifying candidates that may be passed onward
    (at most ``max_evidence``). Nothing is dropped silently: ``qualifying_total``
    and ``truncated_qualifying_count`` state how many qualified, and
    ``candidates`` lists every positively scored passage, qualified or not.
    """

    status: RetrievalStatus
    reason: RetrievalReason
    threshold: Optional[float]
    threshold_calibrated: bool
    query_token_count: int
    corpus_size: int
    max_evidence: int
    evidence: Tuple[RetrievalCandidate, ...] = field(default_factory=tuple)
    qualifying_total: int = 0
    truncated_qualifying_count: int = 0
    candidates: Tuple[RetrievalCandidate, ...] = field(default_factory=tuple)

    @property
    def top1_score(self) -> float:
        """Highest BM25 score in the corpus (0.0 when nothing matched)."""
        return self.candidates[0].score if self.candidates else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status.value,
            "reason": self.reason.value,
            "threshold": self.threshold,
            "threshold_calibrated": self.threshold_calibrated,
            "query_token_count": self.query_token_count,
            "corpus_size": self.corpus_size,
            "max_evidence": self.max_evidence,
            "qualifying_total": self.qualifying_total,
            "truncated_qualifying_count": self.truncated_qualifying_count,
            "evidence": [c.to_dict() for c in self.evidence],
            "candidates": [c.to_dict() for c in self.candidates],
        }

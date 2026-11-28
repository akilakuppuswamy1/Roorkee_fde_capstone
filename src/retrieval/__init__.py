"""Documentation retrieval (Stage 5.4 Slice 2): stdlib BM25, one passage per article."""

from .contracts import (
    Passage,
    Provenance,
    RetrievalCandidate,
    RetrievalReason,
    RetrievalResult,
    RetrievalStatus,
    ThresholdDecision,
)
from .corpus import CorpusError, build_passages, evidence_id_for
from .retriever import DEFAULT_MAX_EVIDENCE, Retriever

__all__ = [
    "CorpusError",
    "DEFAULT_MAX_EVIDENCE",
    "Passage",
    "Provenance",
    "RetrievalCandidate",
    "RetrievalReason",
    "RetrievalResult",
    "RetrievalStatus",
    "Retriever",
    "ThresholdDecision",
    "build_passages",
    "evidence_id_for",
]

"""Deterministic BM25 retriever returning typed, provenance-carrying results."""

from __future__ import annotations

import math
from typing import Any, Optional, Sequence

from . import threshold as _threshold
from .bm25 import BM25Index, tokenize
from .contracts import (
    Passage,
    RetrievalCandidate,
    RetrievalReason,
    RetrievalResult,
    RetrievalStatus,
    ThresholdDecision,
)
from .corpus import DEFAULT_SOURCE_NAME, build_passages

DEFAULT_MAX_EVIDENCE = 3

_UNSET = object()


def _validate_threshold(value: Any) -> Optional[float]:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("threshold must be a number or None.")
    if math.isnan(value) or math.isinf(value) or value < 0:
        raise ValueError("threshold must be a finite, non-negative number.")
    return float(value)


class Retriever:
    """BM25 over ``title + content``, one passage per article.

    ``threshold`` defaults to the frozen module constant; pass an explicit
    value (or ``None``) to override, e.g. during calibration.
    """

    def __init__(
        self,
        documents: Sequence[Any],
        threshold: Any = _UNSET,
        max_evidence: int = DEFAULT_MAX_EVIDENCE,
        source_name: str = DEFAULT_SOURCE_NAME,
    ):
        if isinstance(max_evidence, bool) or not isinstance(max_evidence, int) or max_evidence < 1:
            raise ValueError("max_evidence must be a positive integer.")
        self._passages: tuple[Passage, ...] = build_passages(documents, source_name)
        self._by_id = {p.evidence_id: p for p in self._passages}
        self._index = BM25Index(
            [tokenize(f"{p.provenance.title}\n{p.text}") for p in self._passages]
        )
        self._threshold = _validate_threshold(
            _threshold.RETRIEVAL_MIN_SCORE if threshold is _UNSET else threshold
        )
        self.max_evidence = max_evidence

    @property
    def threshold(self) -> Optional[float]:
        return self._threshold

    @property
    def passages(self) -> tuple[Passage, ...]:
        return self._passages

    def __len__(self) -> int:
        return len(self._passages)

    def get_evidence(self, evidence_id: str) -> Optional[Passage]:
        """Resolve an evidence ID to its passage, or ``None`` if unknown."""
        if not isinstance(evidence_id, str):
            return None
        return self._by_id.get(evidence_id)

    def _result(self, reason: RetrievalReason, token_count: int, **kw: Any) -> RetrievalResult:
        status = (
            RetrievalStatus.EVIDENCE_FOUND
            if reason is RetrievalReason.NONE
            else RetrievalStatus.NO_SUITABLE_RETRIEVAL_EVIDENCE
        )
        return RetrievalResult(
            status=status,
            reason=reason,
            threshold=self._threshold,
            threshold_calibrated=self._threshold is not None,
            query_token_count=token_count,
            corpus_size=len(self._passages),
            max_evidence=self.max_evidence,
            **kw,
        )

    def retrieve(self, query: Any) -> RetrievalResult:
        """Rank all passages for ``query`` and apply the relevance threshold."""
        if not isinstance(query, str) or not query.strip():
            return self._result(RetrievalReason.EMPTY_QUERY, 0)
        tokens = tokenize(query)
        if not tokens:
            return self._result(RetrievalReason.NO_QUERY_TERMS, 0)
        if not self._passages:
            return self._result(RetrievalReason.EMPTY_CORPUS, len(tokens))

        raw = self._index.scores(tokens)
        # Score descending; ties by doc_id then corpus position: fully deterministic.
        order = sorted(
            (i for i, s in enumerate(raw) if s > 0.0),
            key=lambda i: (-raw[i], self._passages[i].source_document_id, i),
        )
        if not order:
            return self._result(RetrievalReason.NO_TERM_OVERLAP, len(tokens))

        thr = self._threshold
        candidates = []
        for rank, i in enumerate(order, start=1):
            p = self._passages[i]
            if thr is None:
                decision = ThresholdDecision.NOT_CALIBRATED
            elif raw[i] >= thr:
                decision = ThresholdDecision.QUALIFIED
            else:
                decision = ThresholdDecision.BELOW_THRESHOLD
            candidates.append(
                RetrievalCandidate(
                    evidence_id=p.evidence_id,
                    source_document_id=p.source_document_id,
                    rank=rank,
                    score=raw[i],
                    passage_text=p.text,
                    provenance=p.provenance,
                    threshold_decision=decision,
                )
            )

        qualifying = [c for c in candidates if c.threshold_decision is ThresholdDecision.QUALIFIED]
        if thr is None:
            return self._result(
                RetrievalReason.THRESHOLD_NOT_CALIBRATED, len(tokens), candidates=tuple(candidates)
            )
        if not qualifying:
            return self._result(
                RetrievalReason.BELOW_THRESHOLD, len(tokens), candidates=tuple(candidates)
            )
        kept = tuple(qualifying[: self.max_evidence])
        return self._result(
            RetrievalReason.NONE,
            len(tokens),
            evidence=kept,
            qualifying_total=len(qualifying),
            truncated_qualifying_count=len(qualifying) - len(kept),
            candidates=tuple(candidates),
        )

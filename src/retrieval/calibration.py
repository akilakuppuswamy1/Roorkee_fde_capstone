"""Development-only retrieval threshold calibration (Stage 5.4 Slice 2).

Data boundary: this module may read ONLY development tickets (subject, body,
``labels.answerable_from_docs``, ``labels.expected_doc_ids``, channel,
``language_fluency``) and the documentation corpus. It never imports or reads
validation tickets or ground-truth responses.

Metric definitions (denominators are explicit):
  * eligible unanswerable ticket: ``answerable_from_docs`` is the boolean False,
    ``expected_doc_ids`` is empty, and the ticket has a non-empty query.
  * false support: an eligible unanswerable ticket whose top-1 BM25 score is
    >= threshold (equivalently: at least one passage would be offered).
  * false-support rate = false_support_count / n_eligible_unanswerable.
  * hit: an eligible answerable ticket where an ``expected_doc_ids`` member is
    among the qualifying top-``max_evidence`` passages.
"""

from __future__ import annotations

import hashlib
import math
from collections import Counter
from dataclasses import dataclass, field
from decimal import ROUND_FLOOR, Decimal
from pathlib import Path
from typing import Any, Optional, Sequence

from src.ingestion.loader import DatasetPurpose, DatasetRole, load_dataset

from .bm25 import tokenize
from .retriever import DEFAULT_MAX_EVIDENCE, Retriever

TARGET_FALSE_SUPPORT_RATE = 0.05
HIT_RATE_TARGET = 0.70
MIN_ELIGIBLE_UNANSWERABLE = 20  # below this a 5% target is < 1 ticket: not meaningful
REQUIRED_ID_PREFIX = "DEV-"
THRESHOLD_GRID = Decimal("0.01")

STATUS_CALIBRATED = "CALIBRATED"
STATUS_BLOCKED = "BLOCKED"

ANSWERABLE = "answerable"
UNANSWERABLE = "unanswerable"


class CalibrationError(ValueError):
    """Raised for structurally invalid calibration input (e.g. wrong data role)."""


@dataclass(frozen=True)
class LabeledSample:
    ticket_id: str
    query: str
    kind: str  # ANSWERABLE or UNANSWERABLE
    expected_doc_ids: tuple[str, ...]
    language_fluency: str
    channel: str


@dataclass(frozen=True)
class IneligibleSample:
    ticket_id: str
    reason: str


def build_query(ticket: dict) -> str:
    """Retrieval query = subject + body only. Labels are never part of it."""
    subject = ticket.get("subject")
    body = ticket.get("body")
    parts = [p for p in (subject, body) if isinstance(p, str) and p.strip()]
    return "\n".join(parts)


def select_eligible_samples(
    tickets: Any, known_doc_ids: set[str], required_id_prefix: Optional[str] = REQUIRED_ID_PREFIX
) -> tuple[list[LabeledSample], list[IneligibleSample]]:
    """Split tickets into eligible labelled samples and explained exclusions.

    Absence of an answer is NOT treated as unanswerable: only the explicit
    boolean label counts, and it must be consistent with ``expected_doc_ids``.
    """
    if not isinstance(tickets, list):
        raise CalibrationError("Tickets must be a list of ticket objects.")
    eligible: list[LabeledSample] = []
    ineligible: list[IneligibleSample] = []
    seen: set[str] = set()
    for pos, t in enumerate(tickets):
        if not isinstance(t, dict):
            ineligible.append(IneligibleSample(f"<position {pos}>", "record_not_an_object"))
            continue
        tid = t.get("ticket_id")
        if not isinstance(tid, str) or not tid.strip():
            ineligible.append(IneligibleSample(f"<position {pos}>", "missing_ticket_id"))
            continue
        if required_id_prefix and not tid.startswith(required_id_prefix):
            raise CalibrationError(
                f"Ticket '{tid}' is not a development ticket (expected prefix "
                f"'{required_id_prefix}'). Calibration is development-only."
            )
        if tid in seen:
            ineligible.append(IneligibleSample(tid, "duplicate_ticket_id"))
            continue
        seen.add(tid)
        labels = t.get("labels")
        if not isinstance(labels, dict) or "answerable_from_docs" not in labels:
            ineligible.append(IneligibleSample(tid, "missing_answerable_label"))
            continue
        ans = labels["answerable_from_docs"]
        if not isinstance(ans, bool):
            ineligible.append(IneligibleSample(tid, "answerable_label_not_boolean"))
            continue
        expected = labels.get("expected_doc_ids", [])
        if not isinstance(expected, list) or not all(isinstance(e, str) for e in expected):
            ineligible.append(IneligibleSample(tid, "expected_doc_ids_malformed"))
            continue
        if ans and not expected:
            ineligible.append(IneligibleSample(tid, "answerable_without_expected_docs"))
            continue
        if not ans and expected:
            ineligible.append(IneligibleSample(tid, "unanswerable_with_expected_docs"))
            continue
        if ans and any(e not in known_doc_ids for e in expected):
            ineligible.append(IneligibleSample(tid, "expected_doc_not_in_corpus"))
            continue
        query = build_query(t)
        if not tokenize(query):
            ineligible.append(IneligibleSample(tid, "empty_query_text"))
            continue
        eligible.append(
            LabeledSample(
                ticket_id=tid,
                query=query,
                kind=ANSWERABLE if ans else UNANSWERABLE,
                expected_doc_ids=tuple(expected),
                language_fluency=str(t.get("language_fluency", "unknown")),
                channel=str(t.get("channel", "unknown")),
            )
        )
    return eligible, ineligible


def false_support_count(scores: Sequence[float], threshold: float) -> int:
    """Number of unanswerable-ticket top-1 scores at or above ``threshold``."""
    return sum(1 for s in scores if s >= threshold)


def false_support_rate(scores: Sequence[float], threshold: float) -> float:
    """false_support_count / len(scores). Undefined (error) for zero samples."""
    if not scores:
        raise CalibrationError("False-support rate is undefined for zero samples.")
    return false_support_count(scores, threshold) / len(scores)


def select_threshold(scores: Sequence[float], target: float = TARGET_FALSE_SUPPORT_RATE) -> float:
    """Smallest two-decimal threshold T with false-support rate <= target.

    With n scores, at most k = floor(n * target) may be at or above T, so T
    must exceed the (k+1)-th highest score v. T is the first 0.01 grid value
    strictly greater than v ("rounded up to two decimals", never equal to v).
    """
    n = len(scores)
    if n == 0:
        raise CalibrationError("Cannot select a threshold from zero samples.")
    k = math.floor(n * target + 1e-12)
    v = sorted(scores, reverse=True)[k]
    t = (Decimal(repr(v)) / THRESHOLD_GRID).to_integral_value(ROUND_FLOOR) * THRESHOLD_GRID
    t += THRESHOLD_GRID
    result = float(t)
    assert false_support_count(scores, result) <= k
    return result


def wilson_upper_bound(successes: int, n: int, z: float = 1.96) -> float:
    """Upper 95% Wilson bound on a proportion (used to state sampling uncertainty)."""
    if n <= 0:
        raise CalibrationError("Wilson bound undefined for n=0.")
    p = successes / n
    denom = 1 + z * z / n
    centre = p + z * z / (2 * n)
    margin = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return min(1.0, (centre + margin) / denom)


@dataclass
class CalibrationResult:
    status: str
    blocked_reason: Optional[str]
    threshold: Optional[float]
    target_false_support_rate: float
    n_tickets_total: int
    n_eligible: int
    n_eligible_unanswerable: int
    n_eligible_answerable: int
    ineligible_reasons: dict[str, int]
    false_support_count: Optional[int] = None
    false_support_rate: Optional[float] = None
    false_support_upper95: Optional[float] = None
    hit_count: Optional[int] = None
    hit_rate: Optional[float] = None
    abstained_answerable_count: Optional[int] = None
    abstention_rate_answerable: Optional[float] = None
    hit_rate_meets_70pct_target: Optional[bool] = None
    hit_rate_by_fluency: dict[str, dict] = field(default_factory=dict)
    hit_rate_by_channel: dict[str, dict] = field(default_factory=dict)
    unanswerable_top1_score_summary: dict[str, float] = field(default_factory=dict)
    inputs: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


def _segment(samples_hits: list[tuple[str, bool]]) -> dict[str, dict]:
    tot: Counter = Counter()
    hit: Counter = Counter()
    for key, h in samples_hits:
        tot[key] += 1
        hit[key] += int(h)
    return {
        k: {"n": tot[k], "hits": hit[k], "hit_rate": round(hit[k] / tot[k], 4)}
        for k in sorted(tot)
    }


def calibrate(
    tickets: Any,
    documents: Sequence[Any],
    target: float = TARGET_FALSE_SUPPORT_RATE,
    min_unanswerable: int = MIN_ELIGIBLE_UNANSWERABLE,
    max_evidence: int = DEFAULT_MAX_EVIDENCE,
    required_id_prefix: Optional[str] = REQUIRED_ID_PREFIX,
    inputs: Optional[dict[str, Any]] = None,
) -> CalibrationResult:
    """Calibrate the retrieval threshold on development tickets.

    Returns ``BLOCKED`` (never a forced threshold) when there are too few
    eligible unanswerable tickets or no eligible answerable ones.
    """
    if not 0 < target < 1:
        raise CalibrationError("target must be between 0 and 1 (exclusive).")
    retriever = Retriever(documents, threshold=None, max_evidence=max_evidence)
    known = {p.source_document_id for p in retriever.passages}
    eligible, ineligible = select_eligible_samples(tickets, known, required_id_prefix)
    reasons = dict(sorted(Counter(i.reason for i in ineligible).items()))
    unans = [s for s in eligible if s.kind == UNANSWERABLE]
    ans = [s for s in eligible if s.kind == ANSWERABLE]

    base = dict(
        target_false_support_rate=target,
        n_tickets_total=len(tickets),
        n_eligible=len(eligible),
        n_eligible_unanswerable=len(unans),
        n_eligible_answerable=len(ans),
        ineligible_reasons=reasons,
        inputs=dict(inputs or {}),
    )
    if len(unans) == 0:
        return CalibrationResult(
            status=STATUS_BLOCKED,
            blocked_reason="zero eligible unanswerable development samples",
            threshold=None,
            **base,
        )
    if len(unans) < min_unanswerable:
        return CalibrationResult(
            status=STATUS_BLOCKED,
            blocked_reason=(
                f"only {len(unans)} eligible unanswerable samples; at least "
                f"{min_unanswerable} are needed for a {target:.0%} target to be meaningful"
            ),
            threshold=None,
            **base,
        )
    if len(ans) == 0:
        return CalibrationResult(
            status=STATUS_BLOCKED,
            blocked_reason="zero eligible answerable samples; coverage cannot be reported",
            threshold=None,
            **base,
        )

    unans_scores = [retriever.retrieve(s.query).top1_score for s in unans]
    thr = select_threshold(unans_scores, target)
    fs = false_support_count(unans_scores, thr)

    final = Retriever(documents, threshold=thr, max_evidence=max_evidence)
    hits: list[tuple[LabeledSample, bool]] = []
    abstained = 0
    for s in ans:
        res = final.retrieve(s.query)
        got = {c.source_document_id for c in res.evidence}
        hits.append((s, bool(got & set(s.expected_doc_ids))))
        abstained += int(not res.evidence)
    hit_n = sum(h for _, h in hits)
    ordered = sorted(unans_scores)
    return CalibrationResult(
        status=STATUS_CALIBRATED,
        blocked_reason=None,
        threshold=thr,
        false_support_count=fs,
        false_support_rate=fs / len(unans),
        false_support_upper95=round(wilson_upper_bound(fs, len(unans)), 4),
        hit_count=hit_n,
        hit_rate=hit_n / len(ans),
        abstained_answerable_count=abstained,
        abstention_rate_answerable=abstained / len(ans),
        hit_rate_meets_70pct_target=(hit_n / len(ans)) >= HIT_RATE_TARGET,
        hit_rate_by_fluency=_segment([(s.language_fluency, h) for s, h in hits]),
        hit_rate_by_channel=_segment([(s.channel, h) for s, h in hits]),
        unanswerable_top1_score_summary={
            "min": round(ordered[0], 4),
            "median": round(ordered[len(ordered) // 2], 4),
            "max": round(ordered[-1], 4),
        },
        **base,
    )


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def calibrate_from_directory(data_dir: str | Path, **kwargs: Any) -> CalibrationResult:
    """Load development tickets and documentation (only) and calibrate."""
    dev = load_dataset(data_dir, DatasetRole.DEVELOPMENT_TICKETS, DatasetPurpose.DEVELOPMENT)
    docs = load_dataset(data_dir, DatasetRole.DOCUMENTATION, DatasetPurpose.RETRIEVAL)
    inputs = {
        "development_tickets_file": dev.path.name,
        "development_tickets_sha256": sha256_file(dev.path),
        "documentation_file": docs.path.name,
        "documentation_sha256": sha256_file(docs.path),
    }
    return calibrate(dev.data, docs.data, inputs=inputs, **kwargs)

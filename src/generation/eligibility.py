"""DRAFT-ELIG-01 v0.1. In-memory permission, never customer-action authority.

Only OfflineTestReviewIngress exists. It models trusted application actions in
offline tests; it is NOT reviewer authentication or production authorization.
Python code executing in this process is trusted (private members are not an
isolation boundary against malicious Python). No assessment enters via tickets.
"""
from copy import deepcopy
from dataclasses import dataclass, field
from enum import Enum
from hashlib import sha256
import json
from math import isfinite
from threading import Lock
from weakref import WeakKeyDictionary

from src.orchestrator import TicketInput
from src.classification.models import ClassificationResult
from src.classification.taxonomy import INTENTS, URGENCIES, COMPLEXITIES, ROUTES
from src.retrieval.threshold import RETRIEVAL_MIN_SCORE
from .contracts import DEFAULT_MODEL, PROMPT_VERSION
from .prompt import build_prompt

POLICY_VERSION = "DRAFT-ELIG-01 v0.1"


class EligibilityState(str, Enum):
    DRAFT_GENERATION_ELIGIBLE = "DRAFT_GENERATION_ELIGIBLE"
    HUMAN_ESCALATION_REQUIRED = "HUMAN_ESCALATION_REQUIRED"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"
    CONFLICTING_EVIDENCE = "CONFLICTING_EVIDENCE"
    PROCESSING_FAILURE = "PROCESSING_FAILURE"
    REVIEW_REQUIRED = "REVIEW_REQUIRED"
    BLOCKED = "BLOCKED"


class Sufficiency(str, Enum):
    CONFIRMED = "CONFIRMED"
    NOT_ESTABLISHED = "NOT_ESTABLISHED"
    NOT_REVIEWED = "NOT_REVIEWED"


class Conflict(str, Enum):
    CLEAR = "CLEAR"
    CONFLICTING = "CONFLICTING"
    AMBIGUOUS = "AMBIGUOUS"
    NOT_ASSESSED = "NOT_ASSESSED"


class Clearance(str, Enum):
    CLEAR = "CLEAR"
    REJECTED = "REJECTED"
    NOT_ASSESSED = "NOT_ASSESSED"


@dataclass(frozen=True)
class OfflineControlFixture:
    """Explicit simulated prerequisites, never evidence of live control readiness."""
    stop_control_available: bool = False
    stop_engaged: bool = True
    accountability_available: bool = False
    corpus_conflict_review_available: bool = False
    safety_controls_available: bool = False

    def ready(self):
        return (self.stop_control_available is True and self.stop_engaged is False
                and self.accountability_available is True
                and self.corpus_conflict_review_available is True
                and self.safety_controls_available is True)


@dataclass(frozen=True)
class EvidenceAssessment:
    sufficiency: Sufficiency = Sufficiency.NOT_REVIEWED
    conflict: Conflict = Conflict.NOT_ASSESSED
    external_context: Clearance = Clearance.NOT_ASSESSED
    # Authentic returned evidence references implicated in a known conflict.
    conflicting_evidence_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class EligibilityDecision:
    state: EligibilityState
    reason_codes: tuple[str, ...]
    ticket_id: str | None = None
    fingerprint: str | None = None
    evidence_ids: tuple[str, ...] = ()
    review_reference: str | None = None
    policy_version: str = POLICY_VERSION
    human_review_required: bool = True
    offline_test_only: bool = True
    live_generation_ready: bool = False
    checks_not_evaluated: tuple[str, ...] = ()
    conflicting_evidence_ids: tuple[str, ...] = ()


@dataclass(eq=False)
class TrustedProcessingContext:
    """Opaque issued context: construction/copying alone grants no authority."""
    ticket: object
    processing: object
    classification: object
    retrieval: object
    query: str | None
    normalized: object
    retriever: object = field(repr=False)
    input_validation_exception: bool = False


_issued = WeakKeyDictionary()


def _digest(value):
    return sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                             allow_nan=False).encode("utf-8")).hexdigest()


def _context_data(context):
    return dict(ticket=context.ticket, processing=context.processing.model_dump(),
                input_validation_exception=context.input_validation_exception,
                classification=(context.classification.model_dump()
                                if context.classification is not None else None),
                retrieval=context.retrieval.to_dict() if context.retrieval is not None else None,
                query=context.query, normalized=context.normalized,
                corpus=[p.to_dict() for p in context.retriever.passages],
                threshold=context.retriever.threshold, max_evidence=context.retriever.max_evidence,
                # Resolver/index changes also invalidate an issued context.
                resolver=[context.retriever.get_evidence(p.evidence_id).to_dict()
                          for p in context.retriever.passages])


def _issue_context(ticket, processing, captured, retriever):
    context = TrustedProcessingContext(deepcopy(ticket), processing.model_copy(deep=True),
        deepcopy(captured.get("classification")), captured.get("retrieval"),
        captured.get("query"), deepcopy(captured.get("normalized")), retriever,
        captured.get("input_validation_exception", False))
    try:
        _issued[context] = (_digest(_context_data(context)), processing.model_copy(deep=True))
    except Exception:
        # Unserializable input/producer corruption never establishes trust.
        _issued[context] = (None, processing.model_copy(deep=True))
    return context


def _original_processing(context):
    if type(context) is TrustedProcessingContext and context in _issued:
        return _issued[context][1].model_copy(deep=True)
    return None


def _binding(ticket, context, model_id):
    if type(context) is not TrustedProcessingContext or context not in _issued:
        raise ValueError("UNTRUSTED_CONTEXT")
    current = _digest(_context_data(context))
    if current != _issued[context][0] or _digest(ticket) != _digest(context.ticket):
        raise ValueError("CONTEXT_CHANGED")
    evidence = context.retrieval.evidence if context.retrieval else ()
    prompt = build_prompt(ticket, evidence)
    return _digest(dict(context=current, prompt=prompt, version=PROMPT_VERSION,
                        model=model_id, policy=POLICY_VERSION)), prompt


@dataclass(eq=False, frozen=True)
class _ReviewToken:
    reference: str


class OfflineTestReviewIngress:
    """Test-only application-controlled review registry, not a production IdP.

    The test author asserts categorical findings and simulated controls here.
    Tokens are identity-registered, exact-context-bound and consumed atomically.
    A token is consumed on every attempted use, including denied attempts.
    """
    def __init__(self, controls=None):
        self.controls = controls if controls is not None else OfflineControlFixture()
        self._reviews = {}
        self._sequence = 0
        self._lock = Lock()

    def assess(self, ticket, context, assessment, *, model_id=DEFAULT_MODEL):
        if type(assessment) is not EvidenceAssessment:
            raise ValueError("INVALID_ASSESSMENT")
        if (type(assessment.sufficiency) is not Sufficiency
                or type(assessment.conflict) is not Conflict
                or type(assessment.external_context) is not Clearance):
            raise ValueError("INVALID_ASSESSMENT")
        binding, _ = _binding(ticket, context, model_id)
        ids = tuple(context.processing.evidence_ids)
        if any(i not in ids for i in assessment.conflicting_evidence_ids):
            raise ValueError("INVALID_CONFLICT_REFERENCE")
        with self._lock:
            self._sequence += 1
            token = _ReviewToken("offline-review-" + str(self._sequence))
            self._reviews[token] = (context, binding, deepcopy(assessment))
        return token

    def _consume(self, token, context, binding):
        with self._lock:
            try:
                record = self._reviews.pop(token, None)
            except TypeError:
                record = None
        if record is None:
            return None, "UNTRUSTED_OR_REPLAYED_REVIEW"
        original, expected, assessment = record
        if original is not context or expected != binding:
            return None, "STALE_OR_MISBOUND_REVIEW"
        return assessment, None


def evaluate_eligibility(ticket, context, *, ingress=None, review=None, model_id=DEFAULT_MODEL):
    """Single-attempt preflight. Preserves original reasons; never clears history."""
    failures, escalations, conflicts, insufficient = [], [], [], []
    binding, assessment, prompt = None, None, None
    identifier = None
    ids, original_reasons = (), ()
    not_evaluated = []
    try:
        validated = TicketInput.model_validate(ticket, strict=True)
        identifier = validated.ticket_id
        if validated.subject is None and validated.channel != "chat":
            raise ValueError()
    except Exception:
        escalations.append("INVALID_INPUT")
    try:
        p = _original_processing(context)
        if p is not None:
            ids, original_reasons = tuple(p.evidence_ids), tuple(p.review_reason)
        binding, prompt = _binding(ticket, context, model_id) if not escalations else (None, None)
        if type(context) is not TrustedProcessingContext or context not in _issued:
            raise ValueError()
        # Ordinary bad customer input stays distinct from a broken producer.
        if p.failure_category:
            if p.failure_category == "input_validation_error" and not context.input_validation_exception:
                escalations.append("INVALID_INPUT")
            else:
                failures.append("PROCESSING_FAILURE")
        elif p.processing_status != "processed":
            failures.append("PROCESSING_FAILURE")
        else:
            c = context.classification
            if not isinstance(c, ClassificationResult):
                failures.append("INVALID_CLASSIFICATION")
            else:
                ClassificationResult.model_validate(c.model_dump(), strict=True)
                if (c.classification_version != "0.2.2" or c.ticket_id != p.ticket_id
                        or c.intent.label not in INTENTS or c.urgency.label not in URGENCIES
                        or c.complexity.label not in COMPLEXITIES or c.routing.destination not in ROUTES):
                    failures.append("INVALID_CLASSIFICATION")
                if c.safety_flags:
                    escalations.append("CLASSIFICATION_SAFETY_FLAGS")
                if c.needs_human_review or c.routing.destination != "auto_respond":
                    escalations.append("CLASSIFICATION_REQUIRES_REVIEW")
                if p.human_review_required is not True:
                    failures.append("CONTRADICTORY_HUMAN_REVIEW_POLICY")
                if p.safety_status != "ESCALATE":
                    failures.append("CONTRADICTORY_SAFETY_STATUS")
                if c.safety_flags and "CLASSIFICATION_SAFETY_FLAGS" not in original_reasons:
                    failures.append("CONTRADICTORY_SAFETY_DECISION")
                if not c.safety_flags and "CLASSIFICATION_SAFETY_FLAGS" in original_reasons:
                    failures.append("CONTRADICTORY_SAFETY_DECISION")
                if c.urgency.label == "high":
                    escalations.append("HIGH_URGENCY")
                if any(d.label == "UNKNOWN" for d in (c.intent, c.urgency, c.complexity)):
                    escalations.append("UNKNOWN_CLASSIFICATION")
                if (not isfinite(c.intent.confidence) or not isfinite(c.urgency.confidence)
                        or not isfinite(c.complexity.confidence)
                        or c.intent.confidence < 0.68 or c.urgency.confidence < 0.68
                        or c.complexity.confidence < 0.40
                        or c.complexity.label not in {"SIMPLE", "MODERATE"}):
                    escalations.append("LOW_CLASSIFICATION_CONFIDENCE")
            labels = ticket.get("labels") if isinstance(ticket, dict) else None
            if isinstance(labels, dict) and labels.get("must_not_auto_respond") is True:
                escalations.append("MUST_NOT_AUTO_RESPOND")
            r = context.retrieval
            if "RETRIEVAL_NOT_CALIBRATED" in original_reasons:
                escalations.append("RETRIEVAL_CALIBRATION_UNAVAILABLE")
            elif r is None or not r.evidence:
                insufficient.append("NO_QUALIFYING_EVIDENCE")
            else:
                if (r.threshold != RETRIEVAL_MIN_SCORE or RETRIEVAL_MIN_SCORE != 28.58
                        or r.threshold_calibrated is not True):
                    failures.append("INVALID_RETRIEVAL")
                # Re-evaluate the exact query using the frozen component. This
                # catches changed index/resolver state, not just changed passages.
                if context.retriever.retrieve(context.query) != r:
                    failures.append("RETRIEVAL_BINDING_FAILURE")
            from .generator import PRIVATE_OR_INSTRUCTION
            external = (ticket.get("subject") or "") + "\n" + ticket.get("body", "")
            if r:
                external += "\n" + "\n".join(e.passage_text for e in r.evidence)
            if PRIVATE_OR_INSTRUCTION.search(external):
                escalations.append("PRIVATE_DATA_OR_INSTRUCTION_INTEGRITY")
    except Exception:
        failures.append("UNTRUSTED_OR_CHANGED_CONTEXT")
        not_evaluated.extend(("classification", "retrieval", "external_context"))

    if type(ingress) is not OfflineTestReviewIngress:
        escalations.append("TRUSTED_REVIEW_UNAVAILABLE")
        not_evaluated.extend(("human_assessment", "operational_controls"))
    else:
        # Consume even when another mandatory veto or a changed context exists.
        assessment, error = ingress._consume(review, context, binding)
        if error:
            if review is None:
                escalations.append("TRUSTED_REVIEW_UNAVAILABLE")
            else:
                failures.append(error)
        if type(ingress.controls) is not OfflineControlFixture or not ingress.controls.ready():
            escalations.append("REQUIRED_CONTROLS_UNAVAILABLE_OR_ENGAGED")
    if assessment:
        if assessment.sufficiency is not Sufficiency.CONFIRMED:
            insufficient.append("SUFFICIENCY_NOT_ESTABLISHED")
        if assessment.conflict is Conflict.CONFLICTING:
            conflicts.append("CONFLICTING_EVIDENCE")
        elif assessment.conflict is Conflict.AMBIGUOUS:
            insufficient.append("AMBIGUOUS_EVIDENCE")
        elif assessment.conflict is not Conflict.CLEAR:
            escalations.append("CONFLICT_CLEARANCE_UNAVAILABLE")
        if assessment.external_context is not Clearance.CLEAR:
            escalations.append("PRIVACY_CLEARANCE_UNAVAILABLE_OR_REJECTED")
    else:
        insufficient.append("SUFFICIENCY_NOT_REVIEWED")
    if model_id != DEFAULT_MODEL:
        failures.append("MODEL_CONFIGURATION_INVALID")
    state = (EligibilityState.PROCESSING_FAILURE if failures else
             EligibilityState.HUMAN_ESCALATION_REQUIRED if escalations else
             EligibilityState.CONFLICTING_EVIDENCE if conflicts else
             EligibilityState.INSUFFICIENT_EVIDENCE if insufficient else
             EligibilityState.DRAFT_GENERATION_ELIGIBLE)
    reasons = tuple(dict.fromkeys((*original_reasons, *failures, *escalations, *conflicts, *insufficient)))
    return EligibilityDecision(state, reasons, identifier, binding, ids,
        getattr(review, "reference", None) if type(review) is _ReviewToken else None,
        checks_not_evaluated=tuple(dict.fromkeys(not_evaluated)),
        conflicting_evidence_ids=assessment.conflicting_evidence_ids if assessment else ()), prompt

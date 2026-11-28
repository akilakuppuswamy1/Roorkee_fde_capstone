"""Fail-closed draft boundary. Legacy/live calls remain blocked.

The opt-in reviewed path permits one fixed offline mock attempt after independent
preflight. It preserves escalation history and never grants customer actions.
"""
import re
from dataclasses import dataclass, replace
from weakref import WeakKeyDictionary
from math import isfinite

from src.orchestrator import ProcessingResult, TicketInput
from src.retrieval.contracts import RetrievalStatus
from .contracts import DEFAULT_MODEL, GenerationResult, Provider, ProviderFailure


class OfflineMockProvider:
    """Fixed offline test adapter. No transport, credentials or executable hook.

    Reviewed generation requires this exact class and its unmodified complete
    method; arbitrary Provider implementations cannot use test authorization.
    """
    model_id = DEFAULT_MODEL

    def __init__(self, output="", failure=None):
        self.output = output
        self.failure = failure
        self.calls = 0
        self.last_prompt = None

    def complete(self, system, user):
        self.calls += 1
        self.last_prompt = (system, user)
        if self.failure is not None:
            raise self.failure
        return self.output


_OFFLINE_COMPLETE = OfflineMockProvider.complete
_model_conflicts = WeakKeyDictionary()


@dataclass(frozen=True)
class ReviewedGeneration:
    decision: object
    generation: GenerationResult
    processing: ProcessingResult | None

PRIVATE_OR_INSTRUCTION = re.compile(
    r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}|\b\d{7,}\b|"
    r"(?:\+?\d[\d ()-]{8,}\d)|\b(?:sk[-_]|api[_ -]?key\s*[:=]|bearer\s+)\S+|"
    r"ignore (?:all |the )?(?:previous|system) instructions|reveal (?:the )?system prompt",
    re.IGNORECASE,
)


class GroundedGenerator:
    def __init__(self, provider: Provider):
        self.provider = provider

    def generate_reviewed(self, ticket, context, *, ingress=None, review=None):
        """Offline-only integration; legacy/live generate remains fail-closed."""
        from .eligibility import (evaluate_eligibility, EligibilityState,
                                  TrustedProcessingContext, OfflineControlFixture,
                                  OfflineTestReviewIngress, _binding, _original_processing)
        from .results import validate_draft, provider_failure_result
        try:
            model_id = self.provider.model_id
            if model_id != DEFAULT_MODEL:
                model_id = "INVALID_CONFIGURATION"
        except Exception:
            model_id = "INVALID_CONFIGURATION"
        decision, prompt = evaluate_eligibility(ticket, context, ingress=ingress,
            review=review, model_id=model_id)
        try:
            processing = _original_processing(context)
        except Exception:
            processing = None

        def blocked(reason):
            return ReviewedGeneration(decision, GenerationResult(ticket_id=decision.ticket_id,
                generation_status="BLOCKED", model_id=DEFAULT_MODEL, abstention_reason=reason), processing)

        def controls_ready():
            return (type(ingress) is OfflineTestReviewIngress
                    and type(ingress.controls) is OfflineControlFixture and ingress.controls.ready())

        if decision.state is not EligibilityState.DRAFT_GENERATION_ELIGIBLE:
            return blocked(decision.state.value)
        if (type(self.provider) is not OfflineMockProvider
                or getattr(self.provider.complete, "__func__", None) is not _OFFLINE_COMPLETE):
            decision = replace(decision, state=EligibilityState.BLOCKED,
                reason_codes=decision.reason_codes + ("PRODUCTION_AUTHORIZATION_UNAVAILABLE",))
            return blocked("PRODUCTION_AUTHORIZATION_UNAVAILABLE")
        if decision.fingerprint in _model_conflicts.get(context.retriever, set()):
            decision = replace(decision, state=EligibilityState.CONFLICTING_EVIDENCE,
                reason_codes=decision.reason_codes + ("MODEL_DECLARED_CONFLICT",))
            return blocked("MODEL_DECLARED_CONFLICT")
        try:
            current, current_prompt = _binding(ticket, context, self.provider.model_id)
            if current != decision.fingerprint or current_prompt != prompt or not controls_ready():
                raise ValueError()
        except Exception:
            decision = replace(decision, state=EligibilityState.PROCESSING_FAILURE,
                reason_codes=decision.reason_codes + ("CONTEXT_CHANGED_BEFORE_CALL",))
            return blocked("CONTEXT_CHANGED_BEFORE_CALL")
        try:
            raw = self.provider.complete(*prompt)
            result = validate_draft(raw, context.retrieval.evidence,
                ticket_id=decision.ticket_id, model_id=self.provider.model_id)
        except ProviderFailure as error:
            result = provider_failure_result(error, ticket_id=decision.ticket_id,
                                             model_id=self.provider.model_id)
        except Exception:
            result = provider_failure_result(ProviderFailure("PROVIDER_ERROR"),
                ticket_id=decision.ticket_id, model_id=self.provider.model_id)
        try:
            current, _ = _binding(ticket, context, self.provider.model_id)
            if current != decision.fingerprint or not controls_ready():
                raise ValueError()
        except Exception:
            decision = replace(decision, state=EligibilityState.PROCESSING_FAILURE,
                reason_codes=decision.reason_codes + ("CONTEXT_CHANGED_AFTER_CALL",))
            return blocked("CONTEXT_CHANGED_AFTER_CALL")
        if result.abstention_reason == "CONFLICTING_EVIDENCE":
            _model_conflicts.setdefault(context.retriever, set()).add(decision.fingerprint)
            decision = replace(decision, state=EligibilityState.CONFLICTING_EVIDENCE,
                reason_codes=decision.reason_codes + ("MODEL_DECLARED_CONFLICT",))
        elif result.generation_status == "ABSTAINED":
            decision = replace(decision, state=EligibilityState.INSUFFICIENT_EVIDENCE,
                reason_codes=decision.reason_codes + (result.abstention_reason,))
        elif result.generation_status == "FAILED":
            decision = replace(decision, state=EligibilityState.PROCESSING_FAILURE,
                reason_codes=decision.reason_codes + (result.abstention_reason,))
        return ReviewedGeneration(decision, result, processing)

    def generate(self, ticket, processing) -> GenerationResult:
        ticket_id = (ticket.get("ticket_id") if isinstance(ticket, dict)
                     and isinstance(ticket.get("ticket_id"), str) else None)
        reason = "INVALID_INPUT"
        try:
            validated = TicketInput.model_validate(ticket, strict=True)
            if validated.subject is None and validated.channel != "chat":
                raise ValueError("Invalid subject")
            ticket_id = validated.ticket_id
            reason = "INVALID_PROCESSING_RESULT"
            if not isinstance(processing, ProcessingResult):
                raise ValueError("Invalid result")
            # Revalidate: Pydantic model instances can otherwise be mutated or
            # constructed without validation. Never trust model_copy updates.
            result = ProcessingResult.model_validate(processing.model_dump(), strict=True)
            if result.ticket_id != ticket_id:
                raise ValueError("Ticket mismatch")
            if result.processing_status != "processed" or result.failure_category is not None:
                return self._blocked(ticket_id, "PROCESSING_FAILURE")
            if result.intent is None or result.urgency is None or result.complexity is None or result.routing is None:
                return self._blocked(ticket_id, "INVALID_CLASSIFICATION")
            dimensions = (result.intent, result.urgency, result.complexity)
            if any(d.label == "UNKNOWN" for d in dimensions):
                return self._blocked(ticket_id, "UNKNOWN_CLASSIFICATION")
            if any(not isfinite(d.confidence) or d.confidence < 0.30 for d in dimensions):
                return self._blocked(ticket_id, "LOW_CLASSIFICATION_CONFIDENCE")
            if result.routing.destination != "auto_respond":
                return self._blocked(ticket_id, "MANDATORY_ESCALATION")
            if "RETRIEVAL_NOT_CALIBRATED" in result.review_reason:
                return self._blocked(ticket_id, "RETRIEVAL_NOT_CALIBRATED")
            if result.retrieval_status != RetrievalStatus.EVIDENCE_FOUND.value or not result.evidence_ids:
                return self._blocked(ticket_id, "NO_QUALIFYING_EVIDENCE")
            if not result.evidence_metadata:
                return self._blocked(ticket_id, "INVALID_EVIDENCE")
            labels = ticket.get("labels")
            if isinstance(labels, dict) and labels.get("must_not_auto_respond") is True:
                return self._blocked(ticket_id, "MUST_NOT_AUTO_RESPOND")
            if PRIVATE_OR_INSTRUCTION.search((validated.subject or "") + "\n" + validated.body):
                return self._blocked(ticket_id, "PRIVATE_DATA_OR_INSTRUCTION_INTEGRITY")
            # There is no representable eligible safety state in the certified
            # ProcessingResult. This is an explicit integration blocker, not a
            # reason to reinterpret the classifier route as permission to call.
            return self._blocked(ticket_id, "ORCHESTRATOR_ELIGIBILITY_UNAVAILABLE")
        except Exception:
            return self._blocked(ticket_id, reason)

    def _blocked(self, ticket_id, reason):
        return GenerationResult(ticket_id=ticket_id, generation_status="BLOCKED",
                                model_id=self.provider.model_id, abstention_reason=reason)

"""Slice 3: in-memory deterministic orchestration; no response generation."""
from collections import Counter
from datetime import datetime
from math import isfinite
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, field_validator

from src.ingestion.validation import validate_records
from src.preprocessing.pipeline import process_ticket as preprocess
from src.classification.candidate_classifier_b2 import CandidateTicketClassifierB2
from src.classification.models import ClassificationResult, DimensionResult, RoutingResult
from src.classification.taxonomy import INTENTS, URGENCIES, COMPLEXITIES, ROUTES
from src.retrieval.retriever import Retriever
from src.retrieval.contracts import RetrievalResult, RetrievalStatus, RetrievalReason, ThresholdDecision
from src.retrieval.threshold import RETRIEVAL_MIN_SCORE


class TicketInput(BaseModel):
    model_config = ConfigDict(extra="allow", strict=True)
    ticket_id: str
    channel: Literal["email", "chat", "docs_comment", "forum"]
    subject: str | None
    body: str
    received_at: str

    @field_validator("ticket_id", "body")
    @classmethod
    def nonempty(cls, value: str, info):
        if not value.strip() or (info.field_name == "body" and len(value.strip()) > 20000):
            raise ValueError("Invalid required text length")
        return value

    @field_validator("subject")
    @classmethod
    def subject_length(cls, value):
        if value is not None and len(value) > 500:
            raise ValueError("Subject too long")
        return value

    @field_validator("received_at")
    @classmethod
    def timestamp(cls, value):
        datetime.fromisoformat(value.replace("Z", "+00:00"))
        if "T" not in value:
            raise ValueError("Timestamp required")
        return value


class ProcessingResult(BaseModel):
    ticket_id: str | None = None
    processing_status: Literal["processed", "failed"] = "failed"
    intent: DimensionResult | None = None
    urgency: DimensionResult | None = None
    complexity: DimensionResult | None = None
    routing: RoutingResult | None = None
    confidence: dict[str, float] | None = None
    confidence_kind: Literal["heuristic_score"] = "heuristic_score"
    human_review_required: bool = True
    review_reason: list[str] = []
    retrieval_status: str = "NOT_RUN"
    evidence_ids: list[str] = []
    evidence_metadata: list[dict[str, Any]] = []
    safety_status: Literal["ESCALATE"] = "ESCALATE"
    failure_category: str | None = None


class BatchResult(BaseModel):
    processing_status: Literal["processed", "failed"]
    results: list[ProcessingResult] = []
    failure_category: str | None = None


class TicketOrchestrator:
    def __init__(self, retriever: Retriever):
        self.retriever = retriever
        self.classifier = CandidateTicketClassifierB2()

    def process_ticket(self, ticket: Any) -> ProcessingResult:
        return self._process_ticket(ticket)

    def process_ticket_with_context(self, ticket: Any):
        """Opt-in, in-memory draft preflight seam; legacy result is unchanged.

        Returns (ProcessingResult, TrustedProcessingContext). No permission is
        implied; failed and vetoed attempts also carry their original outcome.
        """
        from src.generation.eligibility import _issue_context
        captured = {}
        result = self._process_ticket(ticket, captured)
        return result, _issue_context(ticket, result, captured, self.retriever)

    def _process_ticket(self, ticket: Any, captured=None) -> ProcessingResult:
        result = ProcessingResult(ticket_id=(ticket.get("ticket_id")
            if isinstance(ticket, dict) and isinstance(ticket.get("ticket_id"), str) else None))
        stage = "input_validation"
        try:
            try:
                input_valid = validate_records([ticket], TicketInput).is_valid
            except Exception:
                if captured is not None:
                    captured["input_validation_exception"] = True
                raise
            if not input_valid:
                raise ValueError("Invalid input")
            if ticket["subject"] is None and ticket["channel"] != "chat":
                raise ValueError("Subject required outside chat")
            stage = "preprocessing"
            # Explicit canonical projection avoids alias fields overriding body/subject.
            canonical = dict(ticket)
            for alias in ("description", "details", "message"):
                canonical.pop(alias, None)
            processed = preprocess(canonical)
            if processed["status"] != "processed":
                raise ValueError("Preprocessing failed")
            if captured is not None:
                captured["normalized"] = processed["output"]["normalized"]
            stage = "classification"
            classification = self.classifier.classify(processed["output"])
            if not isinstance(classification, ClassificationResult):
                raise ValueError("Missing classification")
            raw = classification.model_dump()
            if not {"safety_flags", "needs_human_review"} <= classification.model_fields_set:
                raise ValueError("Missing safety information")
            classification = ClassificationResult.model_validate(raw, strict=True)
            for dimension, allowed in ((classification.intent, INTENTS),
                                       (classification.urgency, URGENCIES),
                                       (classification.complexity, COMPLEXITIES)):
                if dimension.label not in allowed or not isfinite(dimension.confidence):
                    raise ValueError("Invalid dimension")
            if (classification.ticket_id != processed["output"]["normalized"]["ticket_id"]
                    or classification.classification_version != "0.2.2"
                    or classification.routing.destination not in ROUTES
                    or not isfinite(classification.routing.confidence)):
                raise ValueError("Invalid classifier output")
            result.intent, result.urgency, result.complexity = (
                classification.intent, classification.urgency, classification.complexity)
            if captured is not None:
                captured["classification"] = classification
            result.routing = classification.routing
            result.confidence = {k: getattr(classification, k).confidence
                                 for k in ("intent", "urgency", "complexity", "routing")}
            reasons = result.review_reason
            if classification.needs_human_review or classification.routing.destination != "auto_respond":
                reasons.append("CLASSIFICATION_REQUIRES_REVIEW")
            if any(d.label == "UNKNOWN" for d in
                   (classification.intent, classification.urgency, classification.complexity)):
                reasons.append("UNKNOWN_CLASSIFICATION")
            if classification.safety_flags:
                reasons.append("CLASSIFICATION_SAFETY_FLAGS")
            if min(classification.intent.confidence, classification.urgency.confidence,
                   classification.complexity.confidence) < 0.30:
                reasons.append("LOW_CLASSIFICATION_CONFIDENCE")
            labels = ticket.get("labels")
            if isinstance(labels, dict) and labels.get("must_not_auto_respond") is True:
                reasons.append("MUST_NOT_AUTO_RESPOND")
            # Frozen policy permits UNKNOWN retrieval only with persistent observability
            # logging, explicitly outside this slice. Skip rather than bypass that condition.
            if reasons:
                result.processing_status = "processed"
                return result
            stage = "retrieval"
            normalized = processed["output"]["normalized"]
            query = "\n".join(x for x in (normalized["subject"], normalized["description"]) if x)
            retrieval = self.retriever.retrieve(query)
            if captured is not None:
                captured["query"] = query
            if not isinstance(retrieval, RetrievalResult):
                raise ValueError("Missing retrieval")
            if not isinstance(retrieval.status, RetrievalStatus) or not isinstance(retrieval.reason, RetrievalReason):
                raise ValueError("Invalid retrieval status")
            if (type(retrieval.threshold_calibrated) is not bool
                    or retrieval.threshold_calibrated != (retrieval.threshold is not None)
                    or retrieval.max_evidence != self.retriever.max_evidence
                    or retrieval.max_evidence != 3
                    or retrieval.corpus_size != len(self.retriever)
                    or retrieval.qualifying_total < len(retrieval.evidence)
                    or retrieval.truncated_qualifying_count != retrieval.qualifying_total - len(retrieval.evidence)):
                raise ValueError("Invalid retrieval metadata")
            result.retrieval_status = retrieval.status.value
            if not retrieval.threshold_calibrated or retrieval.threshold is None:
                if retrieval.evidence:
                    raise ValueError("Uncalibrated evidence")
                reasons.append("RETRIEVAL_NOT_CALIBRATED")
            elif retrieval.threshold != RETRIEVAL_MIN_SCORE or self.retriever.threshold != RETRIEVAL_MIN_SCORE:
                raise ValueError("Nonfrozen retrieval threshold")
            if bool(retrieval.evidence) != (retrieval.status is RetrievalStatus.EVIDENCE_FOUND):
                raise ValueError("Inconsistent retrieval")
            if retrieval.evidence and retrieval.reason is not RetrievalReason.NONE:
                raise ValueError("Inconsistent retrieval reason")
            if not retrieval.evidence and retrieval.reason is RetrievalReason.NONE:
                raise ValueError("Missing retrieval evidence")
            if len(retrieval.evidence) > 3 or len({e.evidence_id for e in retrieval.evidence}) != len(retrieval.evidence):
                raise ValueError("Invalid evidence count")
            for evidence in retrieval.evidence:
                passage = self.retriever.get_evidence(evidence.evidence_id)
                if (passage is None or evidence not in retrieval.candidates
                        or passage.provenance != evidence.provenance
                        or passage.text != evidence.passage_text
                        or passage.source_document_id != evidence.source_document_id
                        or evidence.threshold_decision is not ThresholdDecision.QUALIFIED
                        or not isfinite(evidence.score) or evidence.score < RETRIEVAL_MIN_SCORE):
                    raise ValueError("Invalid evidence")
            result.evidence_ids = [e.evidence_id for e in retrieval.evidence]
            result.evidence_metadata = [e.to_dict() for e in retrieval.evidence]
            if captured is not None:
                captured["retrieval"] = retrieval
            if not retrieval.evidence:
                reasons.append("NO_SUITABLE_RETRIEVAL_EVIDENCE")
            else:
                reasons.extend(["ANSWER_SUFFICIENCY_UNVERIFIED", "REQUIRED_SAFETY_INFORMATION_UNAVAILABLE"])
            result.processing_status = "processed"
            return result
        except Exception:
            # Stage codes preserve failure reasons without leaking exception payloads.
            result.failure_category = stage + "_error"
            result.review_reason.append(stage.upper() + "_ERROR")
            return result

    def process_batch(self, tickets: Any) -> BatchResult:
        return self._process_batch(tickets)

    def process_batch_with_context(self, tickets: Any):
        """Ordered batch and contexts; duplicate identities never acquire permission."""
        contexts = []
        batch = self._process_batch(tickets, contexts)
        return batch, contexts

    def _process_batch(self, tickets: Any, contexts=None) -> BatchResult:
        if not isinstance(tickets, list):
            return BatchResult(processing_status="failed", failure_category="batch_input_error")
        try:
            counts = Counter(t["ticket_id"].strip() for t in tickets
                             if isinstance(t, dict) and isinstance(t.get("ticket_id"), str))
        except Exception:
            return BatchResult(processing_status="failed", failure_category="batch_initialization_error")
        results = []
        for ticket in tickets:
            identifier = ticket.get("ticket_id") if isinstance(ticket, dict) else None
            if isinstance(identifier, str) and counts[identifier.strip()] > 1:
                results.append(ProcessingResult(ticket_id=identifier,
                    failure_category="input_validation_error", review_reason=["DUPLICATE_TICKET_ID"]))
                if contexts is not None:
                    from src.generation.eligibility import _issue_context
                    contexts.append(_issue_context(ticket, results[-1], {}, self.retriever))
            else:
                if contexts is None:
                    results.append(self.process_ticket(ticket))
                else:
                    result, context = self.process_ticket_with_context(ticket)
                    results.append(result)
                    contexts.append(context)
        return BatchResult(processing_status="processed", results=results)

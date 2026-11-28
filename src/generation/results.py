"""Independent output validation helpers; these never invoke a provider.

Validating a draft does not establish orchestrator eligibility or permission to
send it. Current orchestrator outputs remain blocked by GroundedGenerator.
"""
from .contracts import GenerationResult, ProviderFailure
from .validation import OutputRejected, validate_output


def validate_draft(raw, evidence, *, ticket_id: str, model_id: str) -> GenerationResult:
    try:
        validated = validate_output(raw, evidence)
        if validated.output.status != "answer":
            return GenerationResult(ticket_id=ticket_id, model_id=model_id,
                generation_status="ABSTAINED", abstention_reason=(
                    "CONFLICTING_EVIDENCE" if validated.output.status == "conflict"
                    else "INSUFFICIENT_OR_AMBIGUOUS_EVIDENCE"))
        ids = validated.output.citations
        return GenerationResult(ticket_id=ticket_id, model_id=model_id,
            generation_status="GENERATED", response_text=validated.output.answer,
            citations=ids, evidence_ids_used=ids,
            evidence_provenance={e.evidence_id: e.provenance.to_dict() for e in validated.evidence},
            validation_status="EXTRACTIVE_ONLY_REVIEW_REQUIRED")
    except OutputRejected as exc:
        return GenerationResult(ticket_id=ticket_id, model_id=model_id,
            generation_status="ABSTAINED", abstention_reason=str(exc), validation_status="INVALID")
    except Exception:
        return GenerationResult(ticket_id=ticket_id, model_id=model_id,
            generation_status="FAILED", abstention_reason="OUTPUT_VALIDATION_FAILURE", validation_status="INVALID")


def provider_failure_result(error: ProviderFailure, *, ticket_id: str, model_id: str) -> GenerationResult:
    return GenerationResult(ticket_id=ticket_id, model_id=model_id, generation_status="FAILED",
                            provider_error_category=error.category, abstention_reason="PROVIDER_FAILURE")

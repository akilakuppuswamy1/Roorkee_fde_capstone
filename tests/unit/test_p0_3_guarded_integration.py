import json
from dataclasses import replace
from unittest.mock import Mock

import pytest

from src.evaluation.harness import EvaluationConfig, main
from src.generation.contracts import DEFAULT_MODEL, ProviderFailure
from src.generation.eligibility import (
    Clearance,
    Conflict,
    EvidenceAssessment,
    EligibilityState,
    OfflineControlFixture,
    OfflineTestReviewIngress,
    Sufficiency,
)
from src.generation.generator import GroundedGenerator, OfflineMockProvider
from src.generation.provider import OpenRouterProvider
from tests.unit.test_generation import answer, ID, SENTENCE
from tests.unit.test_orchestrator import supported_case


READY = OfflineControlFixture(True, False, True, True, True)
APPROVED = EvidenceAssessment(Sufficiency.CONFIRMED, Conflict.CLEAR, Clearance.CLEAR)


@pytest.fixture
def case():
    orchestrator, ticket = supported_case()
    processing, context = orchestrator.process_ticket_with_context(ticket)
    return ticket, processing, context


def reviewed(ticket, context, provider=None, controls=READY, assessment=APPROVED):
    ingress = OfflineTestReviewIngress(controls)
    review = ingress.assess(ticket, context, assessment)
    provider = provider if provider is not None else OfflineMockProvider(answer())
    return GroundedGenerator(provider).generate_reviewed(
        ticket, context, ingress=ingress, review=review
    ), provider


def test_eligible_synthetic_attempt_is_exactly_once(case):
    ticket, _, context = case
    output, provider = reviewed(ticket, context)
    assert output.decision.state is EligibilityState.DRAFT_GENERATION_ELIGIBLE
    assert output.generation.generation_status == "GENERATED"
    assert provider.calls == 1
    assert output.generation.human_review_required
    assert not hasattr(GroundedGenerator, "send")


@pytest.mark.parametrize("scenario", [
    "ineligible", "unknown", "safety", "mandatory_escalation",
    "human_review", "missing_evidence", "invalid_evidence",
    "corpus_conflict", "missing_eligibility", "contradictory",
])
def test_blocked_scenarios_invoke_zero(case, scenario):
    ticket, processing, context = case
    provider = OfflineMockProvider(answer())

    if scenario == "ineligible":
        orchestrator, ticket = supported_case()
        ticket = {**ticket, "labels": {"must_not_auto_respond": True}}
        _, context = orchestrator.process_ticket_with_context(ticket)
    elif scenario == "unknown":
        c = context.classification.model_copy(deep=True)
        c.intent.label = "UNKNOWN"
        context.classification = c
    elif scenario == "safety":
        c = context.classification.model_copy(deep=True)
        c.safety_flags = ["SECURITY_INCIDENT"]
        context.classification = c
    elif scenario == "mandatory_escalation":
        c = context.classification.model_copy(deep=True)
        c.routing.destination = "escalate"
        context.classification = c
    elif scenario == "human_review":
        controls = OfflineControlFixture()
        output, provider = reviewed(ticket, context, provider, controls)
        assert provider.calls == 0
        assert output.generation.generation_status == "BLOCKED"
        return
    elif scenario == "missing_evidence":
        context.retrieval = replace(context.retrieval, evidence=())
    elif scenario == "invalid_evidence":
        bad = replace(context.retrieval.evidence[0], score=28.57)
        context.retrieval = replace(context.retrieval, evidence=(bad,))
    elif scenario == "corpus_conflict":
        assessment = replace(APPROVED, conflict=Conflict.CONFLICTING, conflicting_evidence_ids=(ID,))
        output, provider = reviewed(ticket, context, provider, assessment=assessment)
        assert provider.calls == 0
        assert output.generation.generation_status == "BLOCKED"
        return
    elif scenario == "missing_eligibility":
        output = GroundedGenerator(provider).generate_reviewed(ticket, context)
        assert provider.calls == 0
        assert output.decision.checks_not_evaluated
        return
    elif scenario == "contradictory":
        c = context.classification.model_copy(deep=True)
        c.safety_flags = []
        context.classification = c
        context.processing.review_reason.append("CLASSIFICATION_SAFETY_FLAGS")

    if scenario in {"unknown", "safety", "mandatory_escalation", "missing_evidence",
                    "invalid_evidence", "contradictory"}:
        output = GroundedGenerator(provider).generate_reviewed(ticket, context)
    else:
        ingress = OfflineTestReviewIngress(READY)
        review = ingress.assess(ticket, context, APPROVED)
        output = GroundedGenerator(provider).generate_reviewed(
            ticket, context, ingress=ingress, review=review
        )
    assert provider.calls == 0
    assert output.generation.generation_status == "BLOCKED"


def test_provider_unavailable_blocks_without_transport(monkeypatch):
    orchestrator, ticket = supported_case()
    _, context = orchestrator.process_ticket_with_context(ticket)
    transport = Mock(side_effect=AssertionError("network forbidden"))
    provider = OpenRouterProvider(opener=transport)
    ingress = OfflineTestReviewIngress(READY)
    review = ingress.assess(ticket, context, APPROVED)
    output = GroundedGenerator(provider).generate_reviewed(
        ticket, context, ingress=ingress, review=review
    )
    assert transport.call_count == 0
    assert output.generation.generation_status == "BLOCKED"
    assert provider.model_id == DEFAULT_MODEL


def test_provider_failure_is_failed_once(case):
    ticket, _, context = case
    provider = OfflineMockProvider(failure=ProviderFailure("TIMEOUT"))
    output, provider = reviewed(ticket, context, provider)
    assert provider.calls == 1
    assert output.generation.generation_status == "FAILED"
    assert output.generation.provider_error_category == "TIMEOUT"


@pytest.mark.parametrize("raw", [
    "not json",
    json.dumps({"status": "answer", "answer": "A refund was issued. [" + ID + "]",
                "citations": [ID]}),
])
def test_invalid_response_or_citation_is_rejected(case, raw):
    ticket, _, context = case
    output, provider = reviewed(ticket, context, OfflineMockProvider(raw))
    assert provider.calls == 1
    assert output.generation.generation_status == "ABSTAINED"
    assert output.generation.validation_status == "INVALID"
    assert output.generation.response_text is None


def test_synthetic_harness_logging_and_provider_counts(tmp_path):
    output = tmp_path / "p0-3-output"
    status = main([
        "--synthetic",
        "--output", str(output),
        "--run-id", "p0-3-synthetic",
    ])
    assert status == 0
    run = output / "p0-3-synthetic"
    rows = [json.loads(line) for line in (run / "decisions.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 14
    assert sum(row["provider_invocation_count"] for row in rows) == 9
    assert sum(row["generation_attempted"] for row in rows) == 9
    assert rows[0]["ticket_id"] == "SYNTH-approved"
    assert rows[0]["provider_invocation_status"] == "INVOKED_COMPLETED"
    blocked = [row for row in rows if row["generation_status"] == "BLOCKED"]
    assert len(blocked) == 5
    assert all(row["provider_invocation_count"] == 0 for row in blocked)
    assert all(row["schema_version"] == "fde-decision-log-v2" for row in rows)
    assert all(row["human_review_required"] for row in rows)

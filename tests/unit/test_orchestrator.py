from copy import deepcopy
from dataclasses import replace
from unittest.mock import Mock

import pytest

from src.orchestrator import TicketOrchestrator
from src.classification.candidate_classifier_b2 import CandidateTicketClassifierB2
from src.preprocessing.pipeline import process_ticket
from src.retrieval import Retriever
from src.retrieval.threshold import RETRIEVAL_MIN_SCORE


TICKET = dict(ticket_id="S3-1", channel="chat", subject="API usage question",
              body="How do I use the API pagination cursor and page size documentation?",
              received_at="2026-11-21T10:00:00Z")
DOCS = [dict(doc_id="DOC-API", title="API pagination cursor and page size",
             content="API pagination cursor and page size documentation.")]


@pytest.fixture
def orchestrator():
    return TicketOrchestrator(Retriever(DOCS))


def test_single_matches_frozen_classifier_and_retrieval(orchestrator):
    direct = CandidateTicketClassifierB2().classify(process_ticket(TICKET)["output"])
    result = orchestrator.process_ticket(TICKET)
    assert result.processing_status == "processed"
    assert result.intent == direct.intent
    assert result.routing == direct.routing
    assert result.human_review_required
    assert result.confidence_kind == "heuristic_score"


def test_batch_order_consistency_determinism_and_input_immutable(orchestrator):
    tickets = [TICKET, {**TICKET, "ticket_id": "S3-2"}]
    before = deepcopy(tickets)
    batch = orchestrator.process_batch(tickets)
    assert [r.ticket_id for r in batch.results] == ["S3-1", "S3-2"]
    assert batch.results == [orchestrator.process_ticket(t) for t in tickets]
    assert batch == orchestrator.process_batch(tickets)
    assert tickets == before


def test_empty_batch(orchestrator):
    assert orchestrator.process_batch([]).results == []


@pytest.mark.parametrize("value", [None, {}, "tickets", 42])
def test_invalid_batch_distinguished(orchestrator, value):
    result = orchestrator.process_batch(value)
    assert result.processing_status == "failed"
    assert result.failure_category == "batch_input_error"


def test_duplicate_ids_all_rejected_including_trimmed(orchestrator):
    result = orchestrator.process_batch([TICKET, {**TICKET, "ticket_id": " S3-1 "}])
    assert len(result.results) == 2
    assert all(r.review_reason == ["DUPLICATE_TICKET_ID"] for r in result.results)


@pytest.mark.parametrize("bad", [None, [], "secret", {}, {**TICKET, "body": " "},
    {**TICKET, "ticket_id": 5}, {**TICKET, "channel": "sms"},
    {**TICKET, "received_at": "yesterday"}, {**TICKET, "subject": "x" * 501},
    {**TICKET, "body": "x" * 20001}])
def test_invalid_ticket_isolated(orchestrator, bad):
    result = orchestrator.process_batch([bad, {**TICKET, "ticket_id": "S3-valid-control"}])
    assert len(result.results) == 2
    assert result.results[0].failure_category == "input_validation_error"
    assert result.results[1].processing_status == "processed"
    assert result.results[1].ticket_id == "S3-valid-control"


@pytest.mark.parametrize("bad", [None, {}, "bad"])
def test_missing_invalid_classification(orchestrator, bad):
    orchestrator.classifier.classify = Mock(return_value=bad)
    result = orchestrator.process_ticket(TICKET)
    assert result.failure_category == "classification_error"
    assert result.human_review_required


def test_classifier_exception_sanitized_and_isolated(orchestrator):
    original = orchestrator.classifier.classify
    orchestrator.classifier.classify = Mock(side_effect=[RuntimeError("SECRET CUSTOMER TEXT"), original(process_ticket(TICKET)["output"])])
    result = orchestrator.process_batch([TICKET, {**TICKET, "ticket_id": "S3-2"}])
    assert result.results[0].failure_category == "classification_error"
    assert "SECRET" not in result.model_dump_json()
    # Second classifier fixture has wrong identity: rejected rather than misattributed.
    assert result.results[1].failure_category == "classification_error"


@pytest.mark.parametrize("body", ["xyzzy", "Production is down, complete outage",
                                  "How can I report a security breach?"])
def test_unsafe_unknown_low_confidence_escalates_without_retrieval(orchestrator, body):
    orchestrator.retriever.retrieve = Mock(side_effect=AssertionError("must not retrieve"))
    result = orchestrator.process_ticket({**TICKET, "body": body, "subject": None})
    assert result.human_review_required and result.safety_status == "ESCALATE"
    assert result.retrieval_status == "NOT_RUN"
    orchestrator.retriever.retrieve.assert_not_called()


def test_preprocessed_boundary_and_canonical_query(orchestrator):
    original = orchestrator.classifier.classify
    orchestrator.classifier.classify = Mock(wraps=original)
    orchestrator.retriever.retrieve = Mock(wraps=orchestrator.retriever.retrieve)
    result = orchestrator.process_ticket({**TICKET, "description": "malicious alias"})
    assert result.processing_status == "processed"
    passed = orchestrator.classifier.classify.call_args.args[0]
    assert "normalized" in passed and "features" in passed
    orchestrator.retriever.retrieve.assert_called_once_with(TICKET["subject"] + "\n" + TICKET["body"])


def test_no_evidence_escalates(orchestrator):
    result = orchestrator.process_ticket(TICKET)
    assert result.retrieval_status == "NO_SUITABLE_RETRIEVAL_EVIDENCE"
    assert "NO_SUITABLE_RETRIEVAL_EVIDENCE" in result.review_reason


@pytest.mark.parametrize("bad", [None, {}, "bad"])
def test_invalid_retrieval(orchestrator, bad):
    orchestrator.retriever.retrieve = Mock(return_value=bad)
    assert orchestrator.process_ticket(TICKET).failure_category == "retrieval_error"


def test_retrieval_exception(orchestrator):
    orchestrator.retriever.retrieve = Mock(side_effect=RuntimeError("SENSITIVE"))
    result = orchestrator.process_ticket(TICKET)
    assert result.failure_category == "retrieval_error"
    assert "SENSITIVE" not in result.model_dump_json()


def test_uncalibrated():
    result = TicketOrchestrator(Retriever(DOCS, threshold=None)).process_ticket(TICKET)
    assert "RETRIEVAL_NOT_CALIBRATED" in result.review_reason
    assert result.human_review_required


def test_nonfrozen_threshold_rejected():
    result = TicketOrchestrator(Retriever(DOCS, threshold=0)).process_ticket(TICKET)
    assert result.failure_category == "retrieval_error"


def supported_case():
    # Synthetic support documentation and a natural detailed ticket. Diverse
    # articles provide realistic IDF; repeated query words do not raise BM25.
    documentation = [dict(
        doc_id="DOC-API-PAGINATION",
        title="API pagination: cursor, page size, filters and sorting",
        content=(
            "The list endpoint returns a JSON response containing items and a next_cursor field. "
            "Pass the next_cursor value as the cursor parameter when requesting the following page. "
            "Keep the filters and sorting order identical between requests. Set page_size to control "
            "the number of items returned. An empty next_cursor indicates the final page. "
            "The client should stop fetching at that point. Cursor values are opaque strings; "
            "copy them unchanged and encode query parameters in the URL. The documentation example "
            "shows a Python client iterating through a collection, appending results and checking "
            "for an empty cursor. Use a stable sort field to avoid duplicate entries."
        ),
        category="api", applies_to="REST API", related_docs=[]),
        dict(doc_id="DOC-INVOICE", title="Reading monthly invoices",
             content="Monthly invoices summarize subscription charges and metered usage. Download the PDF from the billing portal. The finance contact receives a receipt after payment."),
        dict(doc_id="DOC-PASSWORD", title="Resetting a forgotten password",
             content="Choose forgot password on the sign in screen. Follow the link delivered to your mailbox and choose a new password. The link expires after thirty minutes."),
        dict(doc_id="DOC-DEPLOY", title="Publishing a release",
             content="Select the application branch and build image. Review the release preview before publishing. The activity panel displays build progress and the deployed revision."),
        dict(doc_id="DOC-BACKUP", title="Scheduling database backups",
             content="Choose a retention period and a daily backup window. Snapshots appear in the storage panel after completion. Restore a snapshot into a separate database before switching traffic."),
        dict(doc_id="DOC-DOMAIN", title="Connecting a custom domain",
             content="Add a hostname in the domains panel. Create the displayed DNS record with your registrar. Certificate issuance begins after DNS verification completes."),
        dict(doc_id="DOC-TEAM", title="Inviting a teammate",
             content="An owner can invite a teammate by email from the members panel. Choose a role before sending the invitation. Pending invitations can be revoked."),
        dict(doc_id="DOC-ALERT", title="Setting notification preferences",
             content="Choose email or mobile notifications for maintenance announcements. Digest preferences determine delivery frequency. Save your selection in the notification panel."),
        dict(doc_id="DOC-THEME", title="Changing the dashboard appearance",
             content="Open display preferences to select a light or dark theme. Font size follows the browser zoom setting. Your selection is remembered on this device.")]
    ticket = {**TICKET, "subject": "API pagination cursor documentation question", "body": (
        "How do I use the list endpoint pagination in a Python client? Please explain the "
        "JSON response items and next_cursor field, the cursor parameter for the following page, "
        "and page_size to control the number of results. Should filters and sorting order stay "
        "identical between requests? I want to iterate through a collection, append results, "
        "stop fetching at the final page when next_cursor is empty, copy opaque strings unchanged, "
        "and encode query parameters in the URL. Where does the documentation example show "
        "a stable sort field to avoid duplicate entries?"
    )}
    orchestrator = TicketOrchestrator(Retriever(documentation))
    classification = orchestrator.classifier.classify(process_ticket(ticket)["output"])
    assert classification.routing.destination == "auto_respond"
    assert not classification.needs_human_review
    retrieval = orchestrator.retriever.retrieve(ticket["subject"] + "\n" + ticket["body"])
    assert retrieval.threshold == RETRIEVAL_MIN_SCORE == 28.58
    assert len(retrieval.evidence) == 1
    assert retrieval.evidence[0].source_document_id == "DOC-API-PAGINATION"
    assert retrieval.evidence[0].score >= RETRIEVAL_MIN_SCORE
    return orchestrator, ticket


def test_authentic_evidence_provenance_and_insufficient_support():
    orchestrator, ticket = supported_case()
    result = orchestrator.process_ticket(ticket)
    direct = orchestrator.retriever.retrieve(ticket["subject"] + "\n" + ticket["body"])
    assert direct.evidence
    assert result.processing_status == "processed"
    assert result.failure_category is None
    assert result.evidence_ids == [e.evidence_id for e in direct.evidence]
    assert result.evidence_metadata == [e.to_dict() for e in direct.evidence]
    assert "ANSWER_SUFFICIENCY_UNVERIFIED" in result.review_reason
    assert result.human_review_required
    assert result.safety_status == "ESCALATE"
    assert orchestrator.retriever.threshold == RETRIEVAL_MIN_SCORE == 28.58


@pytest.mark.parametrize("change", ["id", "provenance", "text", "score", "status"])
def test_forged_evidence_rejected(change):
    orchestrator, ticket = supported_case()
    original = orchestrator.retriever.retrieve(ticket["subject"] + "\n" + ticket["body"])
    evidence = original.evidence[0]
    if change == "id":
        evidence = replace(evidence, evidence_id="fabricated")
    elif change == "provenance":
        evidence = replace(evidence, provenance=replace(evidence.provenance, source_name="forged"))
    elif change == "text":
        evidence = replace(evidence, passage_text="forged")
    elif change == "score":
        evidence = replace(evidence, score=float("nan"))
    else:
        orchestrator.retriever.retrieve = Mock(return_value=replace(original, status="bad"))
    if change != "status":
        orchestrator.retriever.retrieve = Mock(return_value=replace(original, evidence=(evidence,)))
    result = orchestrator.process_ticket(ticket)
    orchestrator.retriever.retrieve.assert_called_once()
    assert result.failure_category == "retrieval_error"
    assert result.evidence_ids == []


def test_missing_required_safety_field(orchestrator):
    classification = orchestrator.classifier.classify(process_ticket(TICKET)["output"])
    classification.model_fields_set.discard("needs_human_review")
    orchestrator.classifier.classify = Mock(return_value=classification)
    assert orchestrator.process_ticket(TICKET).failure_category == "classification_error"


def test_runtime_label_guard(orchestrator):
    result = orchestrator.process_ticket({**TICKET, "labels": {"must_not_auto_respond": True}})
    assert "MUST_NOT_AUTO_RESPOND" in result.review_reason
    assert result.retrieval_status == "NOT_RUN"


def test_preprocessing_failure_sanitized(orchestrator, monkeypatch):
    monkeypatch.setattr("src.orchestrator.preprocess", Mock(return_value={
        "status": "failed", "error": {"message": "SECRET"}}))
    result = orchestrator.process_ticket(TICKET)
    assert result.failure_category == "preprocessing_error"
    assert "SECRET" not in result.model_dump_json()


@pytest.mark.parametrize("mutation", ["label", "confidence", "route", "version"])
def test_invalid_typed_classification(orchestrator, mutation):
    classification = orchestrator.classifier.classify(process_ticket(TICKET)["output"])
    if mutation == "label":
        classification.intent.label = "fabricated"
    elif mutation == "confidence":
        classification.intent.confidence = float("nan")
    elif mutation == "route":
        classification.routing.destination = "fabricated"
    else:
        classification.classification_version = "0.1.0"
    orchestrator.classifier.classify = Mock(return_value=classification)
    assert orchestrator.process_ticket(TICKET).failure_category == "classification_error"


def test_ticket_failure_does_not_stop_subsequent_classifier(orchestrator):
    original = orchestrator.classifier.classify
    def classify(ticket):
        if ticket["normalized"]["ticket_id"] == "S3-1":
            raise RuntimeError("SECRET")
        return original(ticket)
    orchestrator.classifier.classify = classify
    result = orchestrator.process_batch([TICKET, {**TICKET, "ticket_id": "S3-2"}])
    assert result.results[0].failure_category == "classification_error"
    assert result.results[1].processing_status == "processed"

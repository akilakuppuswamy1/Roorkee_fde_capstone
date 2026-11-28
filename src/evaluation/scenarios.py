"""Fixed synthetic evaluation fixtures, not real-ticket review authorization."""
from src.generation.contracts import ProviderFailure
from src.generation.eligibility import (OfflineControlFixture, OfflineTestReviewIngress,
    EvidenceAssessment, Sufficiency, Conflict, Clearance)
from src.generation.generator import OfflineMockProvider
import json

SENTENCE = "The list endpoint returns a JSON response containing items and a next_cursor field."
EVIDENCE_ID = "DOC-API-PAGINATION:chunk:0001"
NAMES = ("approved", "abstain", "conflict", "malformed", "invalid_citation", "unsupported",
         "timeout", "rate_limit", "missing_credentials", "no_review", "controls_missing",
         "privacy_veto", "mandatory_urgency", "no_evidence")


def fixtures():
    docs = [dict(doc_id="DOC-API-PAGINATION", title="API pagination: cursor, page size, filters and sorting",
        content=SENTENCE + " Pass the next_cursor value as the cursor parameter when requesting the following page. "
        "Keep the filters and sorting order identical between requests. Set page_size to control "
        "the number of items returned. An empty next_cursor indicates the final page. "
        "The client should stop fetching at that point. Cursor values are opaque strings; "
        "copy them unchanged and encode query parameters in the URL. The documentation example "
        "shows a Python client iterating through a collection, appending results and checking "
        "for an empty cursor. Use a stable sort field to avoid duplicate entries.",
        category="api", applies_to="REST API", related_docs=[])]
    for identifier, title, content in (
        ("INVOICE", "Reading monthly invoices", "Monthly invoices summarize subscription charges and metered usage. Download the PDF from the billing portal. The finance contact receives a receipt after payment."),
        ("PASSWORD", "Resetting a forgotten password", "Choose forgot password on the sign in screen. Follow the link delivered to your mailbox and choose a new password. The link expires after thirty minutes."),
        ("DEPLOY", "Publishing a release", "Select the application branch and build image. Review the release preview before publishing. The activity panel displays build progress and the deployed revision."),
        ("BACKUP", "Scheduling database backups", "Choose a retention period and a daily backup window. Snapshots appear in the storage panel after completion. Restore a snapshot into a separate database before switching traffic."),
        ("DOMAIN", "Connecting a custom domain", "Add a hostname in the domains panel. Create the displayed DNS record with your registrar. Certificate issuance begins after DNS verification completes."),
        ("TEAM", "Inviting a teammate", "An owner can invite a teammate by email from the members panel. Choose a role before sending the invitation. Pending invitations can be revoked."),
        ("ALERT", "Setting notification preferences", "Choose email or mobile notifications for maintenance announcements. Digest preferences determine delivery frequency. Save your selection in the notification panel."),
        ("THEME", "Changing the dashboard appearance", "Open display preferences to select a light or dark theme. Font size follows the browser zoom setting. Your selection is remembered on this device."),
    ):
        docs.append(dict(doc_id="DOC-" + identifier, title=title, content=content))
    body = ("How do I use the list endpoint pagination in a Python client? Please explain the "
        "JSON response items and next_cursor field, the cursor parameter for the following page, "
        "and page_size to control the number of results. Should filters and sorting order stay "
        "identical between requests? I want to iterate through a collection, append results, "
        "stop fetching at the final page when next_cursor is empty, copy opaque strings unchanged, "
        "and encode query parameters in the URL. Where does the documentation example show "
        "a stable sort field to avoid duplicate entries?")
    records = []
    for name in NAMES:
        records.append(dict(ticket_id="SYNTH-" + name, channel="chat",
            subject="API pagination cursor documentation question",
            body=body + (" Contact test@example.test" if name == "privacy_veto" else
                         " Production is down, urgent immediately." if name == "mandatory_urgency" else ""),
            received_at="2026-11-21T10:00:00Z",
            labels=dict(intent="api_usage_question", urgency="high" if name == "mandatory_urgency" else "low",
                expected_route="escalate" if name == "mandatory_urgency" else "auto_respond",
                answerable_from_docs=True, expected_doc_ids=["DOC-API-PAGINATION"], must_not_auto_respond=False)))
    return records, docs


def provider_for(index):
    name = NAMES[index]
    output = dict(status="answer", answer=SENTENCE + " [" + EVIDENCE_ID + "]", citations=[EVIDENCE_ID])
    if name in {"abstain", "conflict"}:
        output = dict(status=name, answer="", citations=[])
    elif name == "invalid_citation":
        output = dict(status="answer", answer=SENTENCE + " [FORGED:chunk:0001]", citations=["FORGED:chunk:0001"])
    elif name == "unsupported":
        output["answer"] = "A refund has been issued. [" + EVIDENCE_ID + "]"
    failure = {"timeout": "TIMEOUT", "rate_limit": "RATE_LIMITED", "missing_credentials": "CREDENTIALS_MISSING"}.get(name)
    return OfflineMockProvider("not json" if name == "malformed" else json.dumps(output),
                               ProviderFailure(failure) if failure else None)


def test_review_for(index, ticket, context):
    name = NAMES[index]
    if name == "no_review":
        return None, None
    controls = OfflineControlFixture() if name == "controls_missing" else OfflineControlFixture(True, False, True, True, True)
    ingress = OfflineTestReviewIngress(controls)
    # These are fixture findings about the fixed synthetic cases only. Runtime
    # content cannot request them; dataset observation never enters this function.
    assessment = EvidenceAssessment(Sufficiency.CONFIRMED, Conflict.CLEAR, Clearance.CLEAR)
    return ingress, ingress.assess(ticket, context, assessment)

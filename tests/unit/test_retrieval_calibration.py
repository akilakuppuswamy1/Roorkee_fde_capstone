import json
from pathlib import Path

import pytest

from src.ingestion.loader import DatasetLoadError
from src.retrieval import threshold as threshold_module
from src.retrieval.calibration import (
    ANSWERABLE,
    STATUS_BLOCKED,
    STATUS_CALIBRATED,
    UNANSWERABLE,
    CalibrationError,
    build_query,
    calibrate,
    calibrate_from_directory,
    false_support_count,
    false_support_rate,
    select_eligible_samples,
    select_threshold,
    wilson_upper_bound,
)

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"

DOCS = [
    {"doc_id": "DOC-A", "title": "Login errors", "content": "Reset password cookies login credentials lockout"},
    {"doc_id": "DOC-B", "title": "Deploy failures", "content": "Dependency resolution build pin versions rebuild"},
    {"doc_id": "DOC-C", "title": "Invoices", "content": "Billing invoice usage charges period statement"},
]


def ticket(i, answerable, body, expected=None, **extra):
    if expected is None:
        expected = ["DOC-A"] if answerable else []
    t = {
        "ticket_id": f"DEV-{i:04d}",
        "channel": "email",
        "subject": "",
        "body": body,
        "language_fluency": "fluent",
        "labels": {"answerable_from_docs": answerable, "expected_doc_ids": expected},
    }
    t.update(extra)
    return t


def synthetic(n_unans=40, n_ans=10):
    ts = []
    for i in range(n_unans):
        # unanswerable: progressively more overlap with DOC-A vocabulary
        ts.append(ticket(i, False, "login " * (i % 8) + "feature roadmap suggestion " + f"x{i}"))
    for j in range(n_ans):
        ts.append(ticket(1000 + j, True, "login credentials password cookies lockout reset login"))
    return ts


# ---------------- metric correctness ----------------


def test_false_support_metric_hand_computed():
    scores = [0.0, 1.0, 2.0, 3.0, 4.0]
    assert false_support_count(scores, 3.0) == 2  # boundary inclusive: 3.0 and 4.0
    assert false_support_rate(scores, 3.0) == pytest.approx(0.4)
    assert false_support_rate(scores, 4.5) == 0.0
    assert false_support_rate(scores, 0.0) == 1.0


def test_false_support_rate_zero_samples_is_error_not_zero():
    with pytest.raises(CalibrationError):
        false_support_rate([], 1.0)


def test_select_threshold_meets_target_and_is_minimal_on_grid():
    scores = [float(i) / 10 for i in range(100)]  # 0.0 .. 9.9, n=100, k=5
    t = select_threshold(scores, 0.05)
    assert false_support_rate(scores, t) <= 0.05
    assert false_support_count(scores, t) == 5
    assert round(t, 2) == t
    smaller = round(t - 0.01, 2)
    assert false_support_count(scores, smaller) > 5  # one grid step lower fails


def test_select_threshold_never_equals_the_blocking_score():
    # (k+1)-th highest is exactly on the grid; T must be strictly above it
    scores = [1.0] * 20
    t = select_threshold(scores, 0.05)  # k=1 -> v=1.0
    assert t == pytest.approx(1.01)
    assert false_support_count(scores, t) == 0


def test_select_threshold_is_order_independent():
    s = [3.3, 1.1, 9.9, 4.4, 2.2, 7.7] * 5
    assert select_threshold(s) == select_threshold(list(reversed(s))) == select_threshold(sorted(s))


def test_select_threshold_zero_samples_errors():
    with pytest.raises(CalibrationError):
        select_threshold([])


def test_wilson_bound_sane():
    assert wilson_upper_bound(7, 143) == pytest.approx(0.0976, abs=1e-3)
    assert wilson_upper_bound(0, 20) > 0
    with pytest.raises(CalibrationError):
        wilson_upper_bound(0, 0)


# ---------------- eligibility / invalid labels ----------------


def test_absence_of_answer_is_not_treated_as_unanswerable():
    t = ticket(1, False, "login help")
    del t["labels"]["answerable_from_docs"]
    el, inel = select_eligible_samples([t], {"DOC-A"})
    assert el == [] and inel[0].reason == "missing_answerable_label"
    t2 = ticket(2, False, "login help")
    del t2["labels"]
    el, inel = select_eligible_samples([t2], {"DOC-A"})
    assert el == [] and inel[0].reason == "missing_answerable_label"


@pytest.mark.parametrize("value", ["false", "true", 0, 1, None, "no"])
def test_non_boolean_label_is_ineligible(value):
    t = ticket(1, False, "login help")
    t["labels"]["answerable_from_docs"] = value
    el, inel = select_eligible_samples([t], {"DOC-A"})
    assert el == [] and inel[0].reason == "answerable_label_not_boolean"


@pytest.mark.parametrize(
    ("t", "reason"),
    [
        (ticket(1, True, "login help", expected=[]), "answerable_without_expected_docs"),
        (ticket(2, False, "login help", expected=["DOC-A"]), "unanswerable_with_expected_docs"),
        (ticket(3, True, "login help", expected=["DOC-NOPE"]), "expected_doc_not_in_corpus"),
        (ticket(4, True, "login help", expected="DOC-A"), "expected_doc_ids_malformed"),
        (ticket(5, False, "   ", expected=[]), "empty_query_text"),
        (ticket(6, False, "the and of", expected=[]), "empty_query_text"),
    ],
)
def test_inconsistent_labels_are_excluded_with_reason(t, reason):
    el, inel = select_eligible_samples([t], {"DOC-A"})
    assert el == [] and [i.reason for i in inel] == [reason]


def test_duplicate_and_malformed_records_excluded_not_crashing():
    a = ticket(1, False, "login help")
    el, inel = select_eligible_samples([a, dict(a), "junk", {"body": "x"}], {"DOC-A"})
    assert len(el) == 1
    assert sorted(i.reason for i in inel) == [
        "duplicate_ticket_id",
        "missing_ticket_id",
        "record_not_an_object",
    ]


def test_non_list_tickets_rejected():
    with pytest.raises(CalibrationError):
        select_eligible_samples({"a": 1}, set())


def test_labels_not_part_of_query():
    t = ticket(1, True, "body text", expected=["DOC-SECRET"], subject="subj")
    assert build_query(t) == "subj\nbody text"
    assert "DOC-SECRET" not in build_query(t)


# ---------------- zero / insufficient samples -> BLOCKED ----------------


def test_zero_eligible_samples_blocked_not_forced():
    res = calibrate([], DOCS)
    assert res.status == STATUS_BLOCKED and res.threshold is None
    assert res.n_eligible == 0 and "zero eligible unanswerable" in res.blocked_reason


def test_all_labels_invalid_blocked():
    ts = [ticket(i, False, "login help") for i in range(30)]
    for t in ts:
        t["labels"]["answerable_from_docs"] = "no"
    res = calibrate(ts, DOCS)
    assert res.status == STATUS_BLOCKED and res.threshold is None
    assert res.ineligible_reasons == {"answerable_label_not_boolean": 30}


def test_too_few_unanswerable_blocked():
    res = calibrate(synthetic(n_unans=5, n_ans=10), DOCS)
    assert res.status == STATUS_BLOCKED and res.threshold is None
    assert "only 5 eligible unanswerable" in res.blocked_reason


def test_no_answerable_samples_blocked():
    res = calibrate(synthetic(n_unans=30, n_ans=0), DOCS)
    assert res.status == STATUS_BLOCKED and "answerable" in res.blocked_reason


def test_invalid_target_rejected():
    for bad in (0, 1, -0.1, 2):
        with pytest.raises(CalibrationError):
            calibrate(synthetic(), DOCS, target=bad)


# ---------------- successful calibration / reproducibility ----------------


def test_calibration_meets_target_with_explicit_denominator():
    res = calibrate(synthetic(), DOCS)
    assert res.status == STATUS_CALIBRATED
    assert res.n_eligible_unanswerable == 40 and res.n_eligible_answerable == 10
    assert res.false_support_count <= 2  # floor(40 * 0.05)
    assert res.false_support_rate == res.false_support_count / 40 <= 0.05
    assert res.hit_count + (res.n_eligible_answerable - res.hit_count) == 10
    assert 0 <= res.hit_rate <= 1 and 0 <= res.abstention_rate_answerable <= 1


def test_calibration_is_reproducible_and_order_independent():
    ts = synthetic()
    a = calibrate(ts, DOCS).to_dict()
    b = calibrate(ts, DOCS).to_dict()
    c = calibrate(list(reversed(ts)), DOCS).to_dict()
    assert a == b
    assert a["threshold"] == c["threshold"]
    assert a["false_support_count"] == c["false_support_count"]


def test_calibration_independent_of_non_query_ticket_fields_and_answerable_text():
    ts = synthetic()
    base = calibrate(ts, DOCS).threshold
    ts2 = json.loads(json.dumps(ts))
    for t in ts2:
        t["customer_name"] = "Someone"
        t["history"] = {"csat_rating": 1}
    assert calibrate(ts2, DOCS).threshold == base


# ---------------- development-only data boundary ----------------


def test_validation_ticket_ids_rejected():
    ts = synthetic()
    ts.append(ticket(1, False, "login"))
    ts[-1]["ticket_id"] = "VAL-0001"
    with pytest.raises(CalibrationError, match="development-only"):
        calibrate(ts, DOCS)


def test_directory_loader_reads_only_development_and_documentation(tmp_path):
    (tmp_path / "development_tickets.json").write_text(json.dumps(synthetic()), encoding="utf-8")
    (tmp_path / "documentation.json").write_text(json.dumps(DOCS), encoding="utf-8")
    # Poisoned files that must never be read:
    (tmp_path / "validation_tickets.json").write_text("{{ not json", encoding="utf-8")
    (tmp_path / "ground_truth_responses.json").write_text("{{ not json", encoding="utf-8")
    res = calibrate_from_directory(tmp_path)
    assert res.status == STATUS_CALIBRATED
    assert res.inputs["development_tickets_file"] == "development_tickets.json"
    assert set(res.inputs) == {
        "development_tickets_file",
        "development_tickets_sha256",
        "documentation_file",
        "documentation_sha256",
    }


def test_directory_loader_missing_files_error(tmp_path):
    with pytest.raises(DatasetLoadError):
        calibrate_from_directory(tmp_path)


def test_calibration_module_has_no_validation_or_ground_truth_access():
    src = (ROOT / "src" / "retrieval" / "calibration.py").read_text(encoding="utf-8")
    assert "DatasetRole.VALIDATION_TICKETS" not in src
    assert "DatasetRole.GROUND_TRUTH_RESPONSES" not in src
    assert "DatasetPurpose.VALIDATION" not in src and "DatasetPurpose.EVALUATION" not in src
    assert "reference_response" not in src


# ---------------- frozen constant vs real development data ----------------


@pytest.mark.skipif(
    not (RAW / "development_tickets.json").exists() or not (RAW / "documentation.json").exists(),
    reason="development data not present",
)
def test_frozen_threshold_matches_fresh_development_calibration():
    res = calibrate_from_directory(RAW)
    assert res.status == STATUS_CALIBRATED
    assert res.threshold == threshold_module.RETRIEVAL_MIN_SCORE
    assert res.n_eligible_unanswerable > 0
    assert res.false_support_rate <= 0.05
    assert res.false_support_count == 7 and res.n_eligible_unanswerable == 143

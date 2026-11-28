import ast
import copy
import hashlib
import json
from pathlib import Path

import pytest

from src.retrieval import (
    CorpusError,
    Retriever,
    RetrievalReason,
    RetrievalStatus,
    ThresholdDecision,
    build_passages,
    evidence_id_for,
)
from src.retrieval import threshold as threshold_module
from src.retrieval.bm25 import tokenize

ROOT = Path(__file__).resolve().parents[2]
RETRIEVAL_DIR = ROOT / "src" / "retrieval"

DOCS = [
    {
        "doc_id": "DOC-AUTH-001",
        "title": "Resolving invalid credential errors on login",
        "category": "authentication",
        "applies_to": "Console, CLI",
        "content": "Login fails with invalid credentials. Clear cookies and reset the password.",
        "related_docs": ["DOC-AUTH-002"],
    },
    {
        "doc_id": "DOC-DEPLOY-001",
        "title": "Deployment fails during dependency resolution",
        "category": "deployment",
        "applies_to": "CLI",
        "content": "Builds fail during dependency resolution. Pin the dependency versions and rebuild.",
        "related_docs": [],
    },
    {
        "doc_id": "DOC-BILL-001",
        "title": "Understanding your invoice",
        "category": "billing",
        "applies_to": "Console",
        "content": "Invoices list usage charges per service and per billing period.",
        "related_docs": [],
    },
]


def make(threshold=0.01, docs=None, **kw):
    return Retriever(copy.deepcopy(DOCS if docs is None else docs), threshold=threshold, **kw)


# ---------------- determinism / ranking ----------------


def test_ranking_is_deterministic_across_runs_and_instances():
    q = "builds fail during dependency resolution"
    a = make().retrieve(q).to_dict()
    b = make().retrieve(q).to_dict()
    c = make().retrieve(q).to_dict()
    assert a == b == c
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


def test_ties_break_by_doc_id_not_corpus_order():
    twin = lambda i: {"doc_id": i, "content": "alpha beta gamma"}
    fwd = Retriever([twin("DOC-B"), twin("DOC-A")], threshold=0.0)
    rev = Retriever([twin("DOC-A"), twin("DOC-B")], threshold=0.0)
    ids = lambda r: [c.source_document_id for c in r.retrieve("alpha").candidates]
    assert ids(fwd) == ids(rev) == ["DOC-A", "DOC-B"]


def test_exact_match_ranks_first_with_full_fields():
    res = make().retrieve("Resolving invalid credential errors on login")
    top = res.candidates[0]
    assert top.source_document_id == "DOC-AUTH-001"
    assert top.rank == 1
    assert top.score > 0
    assert res.status is RetrievalStatus.EVIDENCE_FOUND
    assert res.evidence[0].evidence_id == "DOC-AUTH-001:chunk:0001"


def test_ranks_are_contiguous_and_scores_non_increasing():
    res = make().retrieve("dependency login invoice charges rebuild cookies")
    assert [c.rank for c in res.candidates] == list(range(1, len(res.candidates) + 1))
    scores = [c.score for c in res.candidates]
    assert scores == sorted(scores, reverse=True)


# ---------------- empty / irrelevant ----------------


@pytest.mark.parametrize("q", ["", "   \n\t", None, 123])
def test_empty_or_non_string_query_returns_no_evidence(q):
    res = make().retrieve(q)
    assert res.status is RetrievalStatus.NO_SUITABLE_RETRIEVAL_EVIDENCE
    assert res.reason is RetrievalReason.EMPTY_QUERY
    assert res.evidence == () and res.candidates == ()


def test_stopword_only_query_returns_no_evidence():
    res = make().retrieve("the and of to a is")
    assert res.status is RetrievalStatus.NO_SUITABLE_RETRIEVAL_EVIDENCE
    assert res.reason is RetrievalReason.NO_QUERY_TERMS
    assert res.evidence == ()


def test_empty_corpus_returns_no_evidence():
    res = Retriever([], threshold=1.0).retrieve("login")
    assert res.status is RetrievalStatus.NO_SUITABLE_RETRIEVAL_EVIDENCE
    assert res.reason is RetrievalReason.EMPTY_CORPUS
    assert res.corpus_size == 0 and res.evidence == ()


def test_irrelevant_query_returns_no_evidence():
    res = make(threshold=0.01).retrieve("zzzz qqqq xylophone")
    assert res.status is RetrievalStatus.NO_SUITABLE_RETRIEVAL_EVIDENCE
    assert res.reason is RetrievalReason.NO_TERM_OVERLAP
    assert res.evidence == ()


# ---------------- threshold ----------------


def test_threshold_boundary_is_inclusive():
    q = "dependency resolution"
    s = make(threshold=0.0).retrieve(q).candidates[0].score
    at = make(threshold=s).retrieve(q)
    assert at.candidates[0].threshold_decision is ThresholdDecision.QUALIFIED
    assert at.status is RetrievalStatus.EVIDENCE_FOUND
    above = make(threshold=s + 1e-9).retrieve(q)
    assert above.candidates[0].threshold_decision is ThresholdDecision.BELOW_THRESHOLD
    assert above.status is RetrievalStatus.NO_SUITABLE_RETRIEVAL_EVIDENCE
    assert above.reason is RetrievalReason.BELOW_THRESHOLD
    assert above.evidence == () and above.candidates  # below-threshold stays visible


def test_uncalibrated_threshold_fails_closed():
    res = Retriever(DOCS, threshold=None).retrieve("dependency resolution")
    assert res.status is RetrievalStatus.NO_SUITABLE_RETRIEVAL_EVIDENCE
    assert res.reason is RetrievalReason.THRESHOLD_NOT_CALIBRATED
    assert not res.threshold_calibrated
    assert res.evidence == ()
    assert all(c.threshold_decision is ThresholdDecision.NOT_CALIBRATED for c in res.candidates)


@pytest.mark.parametrize("bad", [-1, float("nan"), float("inf"), "1.0", True])
def test_invalid_threshold_rejected(bad):
    with pytest.raises(ValueError):
        Retriever(DOCS, threshold=bad)


def test_default_threshold_is_the_frozen_constant():
    assert Retriever(DOCS).threshold == threshold_module.RETRIEVAL_MIN_SCORE


def test_max_evidence_truncation_is_reported_not_silent():
    docs = [{"doc_id": f"D{i}", "content": "alpha beta"} for i in range(5)]
    res = Retriever(docs, threshold=0.0, max_evidence=2).retrieve("alpha")
    assert len(res.evidence) == 2
    assert res.qualifying_total == 5
    assert res.truncated_qualifying_count == 3
    assert len(res.candidates) == 5


@pytest.mark.parametrize("bad", [0, -1, True, 1.5])
def test_invalid_max_evidence_rejected(bad):
    with pytest.raises(ValueError):
        Retriever(DOCS, threshold=0.0, max_evidence=bad)


# ---------------- evidence IDs ----------------


def test_evidence_id_is_stable_and_pure_function_of_doc_id():
    assert evidence_id_for("DOC-X-001") == "DOC-X-001:chunk:0001"
    reordered = list(reversed(DOCS))
    a = {p.source_document_id: p.evidence_id for p in Retriever(DOCS, threshold=0).passages}
    b = {p.source_document_id: p.evidence_id for p in Retriever(reordered, threshold=0).passages}
    assert a == b
    edited = copy.deepcopy(DOCS)
    edited[0]["content"] += " extra words"
    c = {p.source_document_id: p.evidence_id for p in Retriever(edited, threshold=0).passages}
    assert a == c


def test_get_evidence_resolves_ids_and_rejects_unknown():
    r = make()
    p = r.get_evidence("DOC-BILL-001:chunk:0001")
    assert p is not None and p.source_document_id == "DOC-BILL-001"
    assert p.text == DOCS[2]["content"]
    for bad in ("DOC-BILL-001", "DOC-NOPE:chunk:0001", "", None, 5):
        assert r.get_evidence(bad) is None


def test_every_returned_evidence_id_resolves_in_corpus():
    r = make(threshold=0.0)
    res = r.retrieve("login dependency invoice")
    assert res.candidates
    for c in res.candidates:
        assert r.get_evidence(c.evidence_id).source_document_id == c.source_document_id


# ---------------- provenance ----------------


def test_provenance_preserved_and_passage_not_truncated():
    long_doc = {"doc_id": "DOC-LONG", "title": "T", "content": "word " * 5000 + "needle"}
    r = Retriever([long_doc] + copy.deepcopy(DOCS), threshold=0.0, source_name="documentation.json")
    c = r.retrieve("needle")
    ev = c.evidence[0]
    assert ev.passage_text == long_doc["content"]  # full text
    pv = ev.provenance
    assert pv.source_name == "documentation.json"
    assert pv.source_document_id == "DOC-LONG"
    assert pv.corpus_position == 0
    assert pv.content_sha256 == hashlib.sha256(long_doc["content"].encode()).hexdigest()
    assert (pv.passage_index, pv.passage_count) == (1, 1)
    d = ev.to_dict()
    assert d["provenance"]["title"] == "T"
    json.dumps(d)  # serialisable


def test_provenance_carries_category_applies_to_and_related_docs():
    ev = make().retrieve("credential login").evidence[0]
    assert ev.provenance.category == "authentication"
    assert ev.provenance.applies_to == "Console, CLI"
    assert ev.provenance.related_docs == ("DOC-AUTH-002",)


def test_result_objects_are_immutable():
    res = make().retrieve("login")
    with pytest.raises(Exception):
        res.status = RetrievalStatus.EVIDENCE_FOUND
    with pytest.raises(Exception):
        res.evidence[0].score = 0.0


# ---------------- corpus validation ----------------


def test_duplicate_doc_ids_rejected():
    with pytest.raises(CorpusError, match="Duplicate"):
        build_passages([DOCS[0], copy.deepcopy(DOCS[0])])


def test_duplicate_content_with_distinct_ids_is_kept_and_distinct():
    a = {"doc_id": "A", "content": "same words here"}
    b = {"doc_id": "B", "content": "same words here"}
    ps = build_passages([a, b])
    assert [p.evidence_id for p in ps] == ["A:chunk:0001", "B:chunk:0001"]
    assert ps[0].provenance.content_sha256 == ps[1].provenance.content_sha256


@pytest.mark.parametrize("missing", ["doc_id", "content"])
def test_missing_required_fields_rejected(missing):
    doc = copy.deepcopy(DOCS[0])
    del doc[missing]
    with pytest.raises(CorpusError, match=missing):
        build_passages([doc])


@pytest.mark.parametrize("field", ["doc_id", "content"])
@pytest.mark.parametrize("value", ["", "   ", None, 7, ["x"]])
def test_empty_or_wrong_type_required_fields_rejected(field, value):
    doc = copy.deepcopy(DOCS[0])
    doc[field] = value
    with pytest.raises(CorpusError):
        build_passages([doc])


def test_missing_optional_fields_allowed():
    ps = build_passages([{"doc_id": "X", "content": "hello world"}])
    pv = ps[0].provenance
    assert (pv.title, pv.category, pv.applies_to, pv.related_docs) == ("", None, None, ())


@pytest.mark.parametrize(
    "bad",
    [None, "text", b"bytes", {"doc_id": "X"}, 5, [None], ["str"], [[]], [{"doc_id": "X", "content": "c", "related_docs": "oops"}], [{"doc_id": "X", "content": "c", "title": 3}]],
)
def test_malformed_corpus_rejected_not_skipped(bad):
    with pytest.raises(CorpusError):
        build_passages(bad)


def test_one_bad_record_rejects_whole_corpus():
    with pytest.raises(CorpusError):
        Retriever([DOCS[0], {"doc_id": "BAD"}], threshold=0.0)


def test_tokenizer_basics():
    assert tokenize("The Login, FAILED! v2.0") == ["login", "failed", "v2", "0"]
    assert tokenize(None) == [] and tokenize("") == []


# ---------------- static boundary / single-constant checks ----------------


def _imports(path: Path) -> set[str]:
    out = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            out.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0:  # skip relative imports
            out.add(node.module or "")
    return out


def test_retrieval_uses_only_stdlib_and_project_modules():
    import sys

    allowed_roots = set(sys.stdlib_module_names) | {"src", ""}
    for f in RETRIEVAL_DIR.glob("*.py"):
        for mod in _imports(f):
            assert mod.split(".")[0] in allowed_roots, f"{f.name} imports {mod}"


def test_retrieval_package_never_touches_validation_or_ground_truth():
    for f in RETRIEVAL_DIR.glob("*.py"):
        text = f.read_text(encoding="utf-8")
        for forbidden in ("GROUND_TRUTH", "VALIDATION_TICKETS", "ground_truth_responses", "validation_tickets", "DatasetPurpose.VALIDATION", "DatasetPurpose.EVALUATION"):
            code_lines = [l for l in text.splitlines() if forbidden in l and not l.lstrip().startswith(("#", '"""'))]
            # permitted only inside docstrings / comments describing the boundary
            for l in code_lines:
                assert "import" not in l and "load_dataset" not in l, f"{f.name}: {l}"


def test_threshold_constant_defined_in_exactly_one_place():
    defs = []
    for f in RETRIEVAL_DIR.glob("*.py"):
        for node in ast.walk(ast.parse(f.read_text(encoding="utf-8"))):
            targets = []
            if isinstance(node, ast.Assign):
                targets = [t for t in node.targets if isinstance(t, ast.Name)]
            elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                targets = [node.target]
            if any(t.id == "RETRIEVAL_MIN_SCORE" for t in targets):
                defs.append(f.name)
    assert defs == ["threshold.py"]

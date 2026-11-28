"""Evaluation-only data validation/contamination; never supplies runtime answers."""
from collections import Counter
from difflib import SequenceMatcher
from hashlib import sha256
import json
from pathlib import Path
import re

from src.orchestrator import TicketInput
from src.classification.taxonomy import INTENTS, URGENCIES, ROUTES

TAXONOMIES = {"intent": INTENTS, "urgency": URGENCIES, "routing": ROUTES}
LABEL_FIELDS = {"intent": "intent", "urgency": "urgency", "routing": "expected_route"}


class EvaluationDataError(ValueError):
    pass


def file_hash(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def load_array(path):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("DUPLICATE_JSON_KEY")
            result[key] = value
        return result
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8-sig"), object_pairs_hook=unique,
                          parse_constant=lambda _: (_ for _ in ()).throw(ValueError()))
    except Exception:
        raise EvaluationDataError("DATASET_READ_OR_JSON_ERROR") from None
    if not isinstance(data, list):
        raise EvaluationDataError("DATASET_NOT_ARRAY")
    return data


def runtime_ticket(record):
    """Label/reference/history values never enter runtime except the veto flag."""
    if not isinstance(record, dict):
        return record
    result = {key: record[key] for key in ("ticket_id", "channel", "subject", "body", "received_at") if key in record}
    labels = record.get("labels")
    if isinstance(labels, dict) and labels.get("must_not_auto_respond") is True:
        result["labels"] = {"must_not_auto_respond": True}
    return result


def inspect_records(records, doc_ids):
    ids = Counter(r["ticket_id"].strip() for r in records
                  if isinstance(r, dict) and isinstance(r.get("ticket_id"), str))
    findings = []
    for record in records:
        input_errors, actual, label_status = [], {}, {}
        try:
            if isinstance(record, dict) and "reference_response" in record:
                input_errors.append("REFERENCE_RESPONSE_RECORD_FORBIDDEN")
            ticket = TicketInput.model_validate(runtime_ticket(record), strict=True)
            if ticket.subject is None and ticket.channel != "chat":
                input_errors.append("SUBJECT_REQUIRED")
            if ids[ticket.ticket_id.strip()] > 1:
                input_errors.append("DUPLICATE_TICKET_ID")
        except Exception:
            input_errors.append("INVALID_TICKET_SCHEMA")
        labels = record.get("labels") if isinstance(record, dict) else None
        labels = labels if isinstance(labels, dict) else {}
        for dimension, field in LABEL_FIELDS.items():
            value = labels.get(field)
            # Actual UNKNOWN is not one of the supplied official truth labels.
            status = ("MISSING" if field not in labels else "VALID"
                      if isinstance(value, str) and value in TAXONOMIES[dimension] and value != "UNKNOWN" else "INVALID")
            label_status[dimension] = status
            if status == "VALID":
                actual[dimension] = value
        answerable = labels.get("answerable_from_docs")
        expected = labels.get("expected_doc_ids")
        valid_retrieval = (type(answerable) is bool and isinstance(expected, list)
            and all(isinstance(d, str) and d in doc_ids for d in expected)
            and len(expected) == len(set(expected))
            and ((answerable and bool(expected)) or (not answerable and not expected)))
        label_status["retrieval"] = ("MISSING" if "answerable_from_docs" not in labels or "expected_doc_ids" not in labels
                                     else "VALID" if valid_retrieval else "INVALID")
        findings.append(dict(input_errors=input_errors, actual=actual, label_status=label_status,
            expected_doc_ids=expected if valid_retrieval else [],
            answerable_from_docs=answerable if valid_retrieval else None,
            must_not_auto_respond=labels.get("must_not_auto_respond") is True))
    return findings


def text_key(record, method="lower_collapse"):
    if not isinstance(record, dict) or not isinstance(record.get("body"), str):
        return None
    subject = record.get("subject") or ""
    if not isinstance(subject, str):
        return None
    if method == "strip_fields":
        return subject.strip() + "\n" + record["body"].strip()
    if method == "lower_collapse":
        return re.sub(r"\s+", " ", subject + " " + record["body"]).strip().lower()
    raise ValueError("UNKNOWN_NORMALIZATION")


def dataset_quality(records):
    counter = Counter(text_key(r) for r in records if text_key(r) is not None)
    ids = Counter(r.get("ticket_id") for r in records if isinstance(r, dict) and isinstance(r.get("ticket_id"), str))
    return dict(records=len(records), duplicate_id_excess=sum(c - 1 for c in ids.values()),
        duplicate_id_records=sum(c for c in ids.values() if c > 1),
        lower_collapse_duplicate_text_excess=sum(c - 1 for c in counter.values()),
        duplicate_text_records=sum(c for c in counter.values() if c > 1),
        duplicate_text_groups=sum(c > 1 for c in counter.values()),
        unique_texts=len(counter), unkeyable_text_records=sum(text_key(r) is None for r in records))


def overlap_analysis(primary, reference):
    result = {"historical_counts_not_rewritten": {
        "workstream_C": {"dev_duplicate_text_excess": 157, "validation_duplicate_text_excess": 6,
            "exact_overlap_reported": 39, "near_pairs_ge_0_92_reported": 104},
        "slice_1_1": {"strip_fields_validation_matching_records_reported": 45}},
        "normalization": "lower_collapse: lowercase, collapse Unicode whitespace in subject + space + body; strip_fields: trim each field and join with newline"}
    for method in ("lower_collapse", "strip_fields"):
        left = Counter(text_key(r, method) for r in primary if text_key(r, method) is not None)
        right = Counter(text_key(r, method) for r in reference if text_key(r, method) is not None)
        shared = set(left) & set(right)
        result[method] = dict(shared_unique_signatures=len(shared),
            primary_matching_records=sum(left[k] for k in shared),
            reference_matching_records=sum(right[k] for k in shared),
            matching_record_pairs=sum(left[k] * right[k] for k in shared))
    # Weighted record-pair counts; exact pairs are explicitly included, not
    # silently merged with unique text counts. Quick-ratio is only an upper-bound prune.
    left = Counter(text_key(r) for r in primary if text_key(r) is not None)
    right = Counter(text_key(r) for r in reference if text_key(r) is not None)
    pairs, nonexact, examples = 0, 0, []
    for a, ca in left.items():
        for b, cb in right.items():
            matcher = SequenceMatcher(None, a, b, autojunk=True)
            if matcher.real_quick_ratio() >= 0.92 and matcher.quick_ratio() >= 0.92:
                score = matcher.ratio()
                if score >= 0.92:
                    pairs += ca * cb
                    if a != b:
                        nonexact += ca * cb
                    if len(examples) < 20:
                        examples.append(dict(primary_text_sha256=sha256(a.encode()).hexdigest(),
                            reference_text_sha256=sha256(b.encode()).hexdigest(), ratio=score))
    result["near_duplicate"] = dict(method="SequenceMatcher autojunk=True, ordered primary/reference, lower_collapse; ratio >=0.92",
        record_pairs_including_exact=pairs, nonexact_record_pairs=nonexact, examples=examples)
    return result


def reference_coverage(path, records):
    """Evaluation-only inventory. Reference prose is never returned to runtime."""
    data = load_array(path)
    ids = {r.get("ticket_id") for r in records if isinstance(r, dict) and isinstance(r.get("ticket_id"), str)}
    return dict(count=len(data), sha256=file_hash(path),
        matching_ticket_ids=sum(isinstance(r, dict) and isinstance(r.get("ticket_id"), str)
                                and r.get("ticket_id") in ids for r in data),
        response_quality= "NOT MEASURABLE WITH CURRENT IMPLEMENTATION",
        use="evaluation-only coverage; reference_response never enters classifier, retrieval, prompt or mock output")

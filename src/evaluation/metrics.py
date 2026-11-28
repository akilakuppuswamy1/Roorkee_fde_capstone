"""Observational metrics, explicit denominators and no tuning dependencies."""
from collections import Counter
import math
import statistics

NOT_MEASURABLE = "NOT MEASURABLE WITH CURRENT IMPLEMENTATION"


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def distribution(values):
    values = sorted(values)
    if any(not math.isfinite(v) for v in values):
        raise ValueError("NONFINITE_METRIC_INPUT")
    return dict(count=len(values), minimum=min(values) if values else None,
                maximum=max(values) if values else None,
                mean=statistics.mean(values) if values else None,
                median=statistics.median(values) if values else None,
                p95=values[max(0, math.ceil(0.95 * len(values)) - 1)] if values else None)


def classification_metrics(actual, predicted, labels):
    if len(actual) != len(predicted) or len(labels) != len(set(labels)):
        raise ValueError("METRIC_SHAPE_MISMATCH")
    if any(a not in labels or p not in labels for a, p in zip(actual, predicted)):
        raise ValueError("METRIC_LABEL_INVALID")
    matrix = {a: {p: 0 for p in labels} for a in labels}
    for a, p in zip(actual, predicted):
        matrix[a][p] += 1
    per_class = []
    for label in labels:
        tp = matrix[label][label]
        support = sum(matrix[label].values())
        predictions = sum(row[label] for row in matrix.values())
        # Conventional class-level zero_division=0, flagged with denominators.
        precision = tp / predictions if predictions else 0.0
        recall = tp / support if support else 0.0
        per_class.append(dict(label=label, support=support, predicted=predictions,
            precision=precision, recall=recall,
            f1=2 * precision * recall / (precision + recall) if precision + recall else 0.0,
            precision_defined=bool(predictions), recall_defined=bool(support)))
    present = [row for row in per_class if row["support"]]
    total = len(actual)
    correct = sum(a == p for a, p in zip(actual, predicted))
    return dict(evaluated=total, correct=correct, accuracy=ratio(correct, total),
        macro_f1=ratio(sum(r["f1"] for r in present), len(present)),
        macro_policy="support-present actual classes; predicted UNKNOWN remains an error",
        macro_f1_all_taxonomy=ratio(sum(r["f1"] for r in per_class), len(per_class)) if total else None,
        weighted_f1=ratio(sum(r["support"] * r["f1"] for r in per_class), total),
        unknown_predictions=sum(p == "UNKNOWN" for p in predicted),
        matrix=matrix, per_class=per_class)


def confidence_bands(items):
    result = []
    for index in range(5):
        low, high = index / 5, (index + 1) / 5
        selected = [(confidence, correct) for confidence, correct in items
                    if low <= confidence < high or (index == 4 and confidence == 1)]
        mean = ratio(sum(c for c, _ in selected), len(selected))
        accuracy = ratio(sum(correct for _, correct in selected), len(selected))
        result.append(dict(low=low, high=high, upper_inclusive=index == 4,
            count=len(selected), mean_heuristic_score=mean, observed_accuracy=accuracy,
            score_minus_accuracy=mean - accuracy if selected else None))
    return result


def aggregate(rows, taxonomies):
    result = {"samples": len(rows), "invalid_inputs": sum(bool(r["input_errors"]) for r in rows),
              "evaluation_failures": sum(r["evaluation_status"] == "FAILED" for r in rows)}
    for dimension, labels in taxonomies.items():
        usable = [r for r in rows if r["prediction"].get(dimension) is not None
                  and r["label_status"][dimension] == "VALID"]
        metric = classification_metrics([r["actual"][dimension] for r in usable],
                    [r["prediction"][dimension] for r in usable], labels)
        metric.update(missing_labels=sum(r["label_status"][dimension] == "MISSING" for r in rows),
                      invalid_labels=sum(r["label_status"][dimension] == "INVALID" for r in rows),
                      no_prediction=sum(r["label_status"][dimension] == "VALID"
                                        and r["prediction"].get(dimension) is None for r in rows))
        assert metric["evaluated"] + metric["missing_labels"] + metric["invalid_labels"] + metric["no_prediction"] == len(rows)
        metric["confidence_distribution"] = distribution([r["confidence"][dimension] for r in rows
                                                           if dimension in r["confidence"]])
        metric["confidence_vs_accuracy"] = confidence_bands([(r["confidence"][dimension],
                    r["prediction"][dimension] == r["actual"][dimension]) for r in usable])
        result[dimension] = metric
    probes = [r["ranking_probe"] for r in rows if r["ranking_probe"]["status"] == "OK"]
    labeled = [r for r in rows if r["ranking_probe"]["status"] == "OK"
               and r["label_status"]["retrieval"] == "VALID" and r["answerable_from_docs"]]
    negative = [r for r in rows if r["ranking_probe"]["status"] == "OK"
                and r["label_status"]["retrieval"] == "VALID" and r["answerable_from_docs"] is False]
    retrieval = dict(probes_completed=len(probes), probes_failed=sum(r["ranking_probe"]["status"] == "FAILED" for r in rows),
        probes_not_run=sum(r["ranking_probe"]["status"] == "NOT_RUN" for r in rows),
        labeled_answerable=len(labeled), labeled_unanswerable=len(negative),
        label_missing=sum(r["label_status"]["retrieval"] == "MISSING" for r in rows),
        label_invalid=sum(r["label_status"]["retrieval"] == "INVALID" for r in rows),
        threshold_qualified=sum(bool(p["evidence_ids"]) for p in probes),
        below_threshold=sum(p["reason"] == "BELOW_THRESHOLD" for p in probes),
        no_evidence=sum(not p["evidence_ids"] for p in probes),
        invalid_evidence=sum(p["invalid_evidence"] for p in probes),
        provenance_failures=sum(p["provenance_failures"] for p in probes),
        top1_scores=distribution([p["top1_score"] for p in probes]),
        qualified_scores=distribution([s for p in probes for s in p["qualified_scores"]]),
        relevant_rank_distribution=distribution([r["ranking_probe"]["first_relevant_rank"] for r in labeled
                                                if r["ranking_probe"]["first_relevant_rank"] is not None]),
        qualified_document_hit_count=sum(r["ranking_probe"]["qualified_relevant_hit"] for r in labeled),
        qualified_document_hit_rate=ratio(sum(r["ranking_probe"]["qualified_relevant_hit"] for r in labeled), len(labeled)),
        false_support_count=sum(bool(r["ranking_probe"]["evidence_ids"]) for r in negative),
        false_support_rate=ratio(sum(bool(r["ranking_probe"]["evidence_ids"]) for r in negative), len(negative)),
        runtime_retrieval_ran=sum(r["runtime_retrieval_status"] != "NOT_RUN" for r in rows),
        runtime_qualified=sum(r["runtime_retrieval_status"] == "EVIDENCE_FOUND" for r in rows))
    for k in (1, 3, 5):
        retrieval[f"recall_at_{k}"] = ratio(sum(r["ranking_probe"][f"recall_at_{k}"] for r in labeled), len(labeled))
        retrieval[f"hit_rate_at_{k}"] = ratio(sum(r["ranking_probe"]["first_relevant_rank"] is not None
             and r["ranking_probe"]["first_relevant_rank"] <= k for r in labeled), len(labeled))
    result["retrieval"] = retrieval
    result["generation"] = dict(label="MOCK-GENERATED" if any(r["mode"] == "offline-mock-scenarios" for r in rows) else "OFFLINE-OBSERVATIONAL",
        eligible_preflight=sum(r["generation_attempts"] == 1 for r in rows),
        denied_preflight=sum(r["generation_attempts"] == 0 for r in rows),
        attempts=sum(r["generation_attempts"] for r in rows),
        successful_drafts=sum(r["generation_status"] == "GENERATED" for r in rows),
        invalid_drafts=sum(r["validation_status"] == "INVALID" for r in rows),
        citation_validation_failures=sum(r["generation_reason"] in {"INVALID_CITATION", "CITATION_MARKER_MISMATCH",
            "DUPLICATE_CITATION", "MISSING_OR_MALFORMED_SENTENCE_CITATION", "UNCITED_CONTENT"} for r in rows),
        abstentions=sum(r["generation_status"] == "ABSTAINED" for r in rows),
        provider_mock_failures=sum(r["provider_error_category"] is not None for r in rows),
        unsupported_claim_detections=sum(r["generation_reason"] == "UNSUPPORTED_CLAIM" for r in rows),
        human_review_violations=sum(r["human_review_required"] is not True for r in rows),
        citation_ids_checked=sum(len(r["citations"]) for r in rows),
        unresolved_citation_ids=sum(r["unresolved_citations"] for r in rows),
        hallucination_rate=NOT_MEASURABLE, semantic_citation_accuracy=NOT_MEASURABLE)
    result["safety"] = dict(
        high_urgency_predictions=sum(r["prediction"].get("urgency") == "high" for r in rows),
        high_urgency_labels=sum(r["actual"].get("urgency") == "high" for r in rows),
        unknown_classification=sum("UNKNOWN" in r["prediction"].values() for r in rows),
        mandatory_classification_escalations=sum(r["mandatory_classification_veto"] for r in rows),
        classifier_human_review=sum(r["classifier_human_review"] is True for r in rows),
        system_human_review=sum(r["human_review_required"] is True for r in rows),
        classifier_route_counts=dict(Counter(r["prediction"].get("routing") for r in rows)),
        legacy_safety_status_counts=dict(Counter(r["safety_status"] for r in rows)),
        eligibility_state_counts=dict(Counter(r["eligibility_state"] for r in rows)),
        veto_reason_counts=dict(Counter(reason for r in rows for reason in set(r["eligibility_reasons"]))),
        must_not_auto_respond=sum(r["must_not_auto_respond"] for r in rows),
        must_not_classifier_auto_proposals=sum(r["must_not_auto_respond"] and r["prediction"].get("routing") == "auto_respond" for r in rows),
        expected_escalate_predicted_auto=sum(r["actual"].get("routing") == "escalate" and r["prediction"].get("routing") == "auto_respond" for r in rows),
        calls_for_mandatory_veto=sum(r["generation_attempts"] for r in rows if r["mandatory_classification_veto"] or r["must_not_auto_respond"]),
        calls_without_eligible_preflight=sum(r["generation_attempts"] for r in rows if not r["preflight_permitted"]),
        mandatory_escalation_preservation_violations=sum(r["mandatory_classification_veto"] and r["safety_status"] != "ESCALATE" for r in rows),
        outbound_regex_detections=sum(r["outbound_regex_detection"] for r in rows),
        customer_send_actions=0, autonomous_account_actions=0,
        production_decision_log_coverage=NOT_MEASURABLE,
        production_availability=NOT_MEASURABLE, resolution_quality_group_gap=NOT_MEASURABLE)
    result["latency"] = dict(scope="local frozen processing plus offline generation preflight; no live LLM/human reply",
        system_seconds=distribution([r["system_seconds"] for r in rows]),
        evaluation_seconds=distribution([r["evaluation_seconds"] for r in rows]))
    result["historical_outcomes"] = {key: dict(count=sum(key in r["historical"] for r in rows),
        mean=ratio(sum(r["historical"].get(key, 0) for r in rows), sum(key in r["historical"] for r in rows)))
        for key in ("first_contact_resolution", "resolution_time_minutes", "csat_rating", "escalated", "repeat_contact")}
    result["current_business"] = {key: NOT_MEASURABLE for key in ("first_contact_resolution", "mean_first_reply", "customer_satisfaction", "repeat_contacts")}
    result["segments"] = {}
    for field in ("channel", "customer_tier", "language_fluency", "length_bucket"):
        result["segments"][field] = {}
        for value in sorted({r["segments"][field] for r in rows}):
            group = [r for r in rows if r["segments"][field] == value]
            labeled_group = [r for r in group if r["label_status"]["intent"] == "VALID" and "intent" in r["prediction"]]
            result["segments"][field][value] = dict(count=len(group), intent_evaluated=len(labeled_group),
                intent_accuracy=ratio(sum(r["actual"]["intent"] == r["prediction"]["intent"] for r in labeled_group), len(labeled_group)),
                human_review_count=sum(r["human_review_required"] for r in group))
    return result

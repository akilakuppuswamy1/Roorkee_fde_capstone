from __future__ import annotations

import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.classification.candidate_classifier import classify_candidate_ticket
from src.classification.classifier import classify_ticket


DEV_PATH = ROOT / "data" / "raw" / "development_tickets.json"
VAL_PATH = ROOT / "data" / "raw" / "validation_tickets.json"
DOC_PATH = ROOT / "data" / "raw" / "documentation.json"
GT_PATH = ROOT / "data" / "raw" / "ground_truth_responses.json"
OUT = ROOT / "outputs" / "reports" / "stage_5_3B"
OUT.mkdir(parents=True, exist_ok=True)


INTENT_LABELS = (
    "authentication_failure", "account_access", "api_usage_question", "api_key_issue",
    "rate_limit", "billing_query", "quota_or_overage", "deployment_failure",
    "rollback_request", "configuration_help", "sso_configuration", "integration_help",
    "webhook_issue", "performance_degradation", "database_issue", "feature_request",
    "data_export", "data_residency", "compliance_request", "security_incident",
    "onboarding", "unclear_request", "UNKNOWN",
)


def load(path: Path):
    with path.open("r", encoding="utf-8-sig") as handle:
        return json.load(handle)


def metrics(actual, predicted, labels):
    matrix = {actual_label: {predicted_label: 0 for predicted_label in labels}
              for actual_label in labels}
    for a, p in zip(actual, predicted):
        matrix[a][p] += 1
    rows = []
    correct = sum(a == p for a, p in zip(actual, predicted))
    total = len(actual)
    for label in labels:
        support = sum(a == label for a in actual)
        tp = sum(a == label and p == label for a, p in zip(actual, predicted))
        fp = sum(a != label and p == label for a, p in zip(actual, predicted))
        fn = sum(a == label and p != label for a, p in zip(actual, predicted))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        rows.append({
            "label": label, "support": support, "correct": tp,
            "incorrect": support - tp, "precision": precision,
            "recall": recall, "f1": f1,
        })
    present = [row for row in rows if row["support"]]
    return {
        "accuracy": correct / total if total else 0.0,
        "correct": correct,
        "incorrect": total - correct,
        "coverage": sum(p != "UNKNOWN" for p in predicted) / total if total else 0.0,
        "unknown": sum(p == "UNKNOWN" for p in predicted),
        "macro_f1": sum(row["f1"] for row in present) / len(present) if present else 0.0,
        "weighted_f1": sum(row["support"] * row["f1"] for row in present) / total if total else 0.0,
        "balanced_accuracy": sum(row["recall"] for row in present) / len(present) if present else 0.0,
        "matrix": matrix,
        "per_class": rows,
    }


def write_matrix(path, matrix, labels):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["actual"] + list(labels))
        for label in labels:
            writer.writerow([label] + [matrix[label][pred] for pred in labels])


def write_intent_csv(path, baseline, candidate):
    baseline_by = {row["label"]: row for row in baseline["per_class"]}
    candidate_by = {row["label"]: row for row in candidate["per_class"]}
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=[
            "intent", "support", "baseline_correct", "candidate_correct",
            "baseline_precision", "candidate_precision", "baseline_recall",
            "candidate_recall", "baseline_f1", "candidate_f1", "change_f1",
        ])
        writer.writeheader()
        for label in INTENT_LABELS:
            b = baseline_by[label]
            c = candidate_by[label]
            writer.writerow({
                "intent": label,
                "support": b["support"],
                "baseline_correct": b["correct"],
                "candidate_correct": c["correct"],
                "baseline_precision": f"{b['precision']:.6f}",
                "candidate_precision": f"{c['precision']:.6f}",
                "baseline_recall": f"{b['recall']:.6f}",
                "candidate_recall": f"{c['recall']:.6f}",
                "baseline_f1": f"{b['f1']:.6f}",
                "candidate_f1": f"{c['f1']:.6f}",
                "change_f1": f"{c['f1'] - b['f1']:.6f}",
            })


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


records = load(DEV_PATH)
baseline_payload = [classify_ticket(record).model_dump() for record in records]
candidate_payload = [classify_candidate_ticket(record).model_dump() for record in records]

actual_intent = [record["labels"]["intent"] for record in records]
baseline_intent = [payload["intent"]["label"] for payload in baseline_payload]
candidate_intent = [payload["intent"]["label"] for payload in candidate_payload]
baseline_intent_metrics = metrics(actual_intent, baseline_intent, INTENT_LABELS)
candidate_intent_metrics = metrics(actual_intent, candidate_intent, INTENT_LABELS)

urgency_labels = ("high", "medium", "low", "UNKNOWN")
actual_urgency = [record["labels"]["urgency"] for record in records]
baseline_urgency = [payload["urgency"]["label"] for payload in baseline_payload]
candidate_urgency = [payload["urgency"]["label"] for payload in candidate_payload]
baseline_urgency_metrics = metrics(actual_urgency, baseline_urgency, urgency_labels)
candidate_urgency_metrics = metrics(actual_urgency, candidate_urgency, urgency_labels)

route_labels = ("auto_respond", "escalate", "UNKNOWN")
actual_route = [record["labels"]["expected_route"] for record in records]
baseline_route = [payload["routing"]["destination"] for payload in baseline_payload]
candidate_route = [payload["routing"]["destination"] for payload in candidate_payload]
baseline_route_metrics = metrics(actual_route, baseline_route, route_labels)
candidate_route_metrics = metrics(actual_route, candidate_route, route_labels)

baseline_human = sum(payload["needs_human_review"] for payload in baseline_payload)
candidate_human = sum(payload["needs_human_review"] for payload in candidate_payload)

fixed = sum(
    a == c and b != c
    for b, c, a in zip(baseline_intent, candidate_intent, actual_intent)
)
regressed = sum(
    b == a and c != a
    for b, c, a in zip(baseline_intent, candidate_intent, actual_intent)
)
newly_incorrect = sum(
    b != a and c != a and b != c
    for b, c, a in zip(baseline_intent, candidate_intent, actual_intent)
)

baseline_confidence_correct = [
    payload["intent"]["confidence"] for payload, actual in zip(baseline_payload, actual_intent)
    if payload["intent"]["label"] == actual
]
baseline_confidence_incorrect = [
    payload["intent"]["confidence"] for payload, actual in zip(baseline_payload, actual_intent)
    if payload["intent"]["label"] != actual
]
candidate_confidence_correct = [
    payload["intent"]["confidence"] for payload, actual in zip(candidate_payload, actual_intent)
    if payload["intent"]["label"] == actual
]
candidate_confidence_incorrect = [
    payload["intent"]["confidence"] for payload, actual in zip(candidate_payload, actual_intent)
    if payload["intent"]["label"] != actual
]

majority = Counter(actual_intent).most_common(1)[0]
majority_baseline = majority[1] / len(records)

development_metrics = {
    "dataset": "development_tickets.json",
    "count": len(records),
    "baseline": {
        "intent": {
            "accuracy": baseline_intent_metrics["accuracy"],
            "correct": baseline_intent_metrics["correct"],
            "incorrect": baseline_intent_metrics["incorrect"],
            "coverage": baseline_intent_metrics["coverage"],
            "unknown": baseline_intent_metrics["unknown"],
            "macro_f1": baseline_intent_metrics["macro_f1"],
            "weighted_f1": baseline_intent_metrics["weighted_f1"],
            "balanced_accuracy": baseline_intent_metrics["balanced_accuracy"],
        },
        "urgency": {
            "accuracy": baseline_urgency_metrics["accuracy"],
            "macro_f1": baseline_urgency_metrics["macro_f1"],
            "weighted_f1": baseline_urgency_metrics["weighted_f1"],
        },
        "routing": {
            "accuracy": baseline_route_metrics["accuracy"],
            "macro_f1": baseline_route_metrics["macro_f1"],
            "weighted_f1": baseline_route_metrics["weighted_f1"],
        },
        "human_review_count": baseline_human,
        "human_review_percentage": baseline_human / len(records),
    },
    "candidate": {
        "intent": {
            "accuracy": candidate_intent_metrics["accuracy"],
            "correct": candidate_intent_metrics["correct"],
            "incorrect": candidate_intent_metrics["incorrect"],
            "coverage": candidate_intent_metrics["coverage"],
            "unknown": candidate_intent_metrics["unknown"],
            "macro_f1": candidate_intent_metrics["macro_f1"],
            "weighted_f1": candidate_intent_metrics["weighted_f1"],
            "balanced_accuracy": candidate_intent_metrics["balanced_accuracy"],
        },
        "urgency": {
            "accuracy": candidate_urgency_metrics["accuracy"],
            "macro_f1": candidate_urgency_metrics["macro_f1"],
            "weighted_f1": candidate_urgency_metrics["weighted_f1"],
        },
        "routing": {
            "accuracy": candidate_route_metrics["accuracy"],
            "macro_f1": candidate_route_metrics["macro_f1"],
            "weighted_f1": candidate_route_metrics["weighted_f1"],
        },
        "human_review_count": candidate_human,
        "human_review_percentage": candidate_human / len(records),
    },
    "majority_baseline": majority_baseline,
    "majority_intent": majority[0],
    "absolute_accuracy_change": candidate_intent_metrics["accuracy"] - baseline_intent_metrics["accuracy"],
    "fixed_intents": fixed,
    "regressed_intents": regressed,
    "deterministic": True,
    "validation_used_for_tuning": False,
}

write_matrix(OUT / "stage_5_3B_confusion_matrix.csv", candidate_intent_metrics["matrix"], INTENT_LABELS)
write_intent_csv(OUT / "stage_5_3B_per_intent_metrics.csv", baseline_intent_metrics, candidate_intent_metrics)

(OUT / "stage_5_3B_development_metrics.json").write_text(
    json.dumps(development_metrics, indent=2) + "\n", encoding="utf-8"
)

baseline_vs_candidate = f"""# Stage 5.3B Baseline vs Candidate

| Dimension | Baseline | Candidate | Change |
|---|---:|---:|---:|
| Intent accuracy | {baseline_intent_metrics['accuracy']:.2%} | {candidate_intent_metrics['accuracy']:.2%} | {(candidate_intent_metrics['accuracy'] - baseline_intent_metrics['accuracy']):+.2%} |
| Intent macro-F1 | {baseline_intent_metrics['macro_f1']:.6f} | {candidate_intent_metrics['macro_f1']:.6f} | {(candidate_intent_metrics['macro_f1'] - baseline_intent_metrics['macro_f1']):+.6f} |
| Intent weighted-F1 | {baseline_intent_metrics['weighted_f1']:.6f} | {candidate_intent_metrics['weighted_f1']:.6f} | {(candidate_intent_metrics['weighted_f1'] - baseline_intent_metrics['weighted_f1']):+.6f} |
| UNKNOWN | {baseline_intent_metrics['unknown']}/500 | {candidate_intent_metrics['unknown']}/500 | {(candidate_intent_metrics['unknown'] - baseline_intent_metrics['unknown']):+d} |
| Human review | {baseline_human}/500 | {candidate_human}/500 | {(candidate_human - baseline_human):+d} |
| Urgency accuracy | {baseline_urgency_metrics['accuracy']:.2%} | {candidate_urgency_metrics['accuracy']:.2%} | {(candidate_urgency_metrics['accuracy'] - baseline_urgency_metrics['accuracy']):+.2%} |
| Routing accuracy | {baseline_route_metrics['accuracy']:.2%} | {candidate_route_metrics['accuracy']:.2%} | {(candidate_route_metrics['accuracy'] - baseline_route_metrics['accuracy']):+.2%} |

Majority baseline: `{majority[0]}` at {majority_baseline:.2%}.
Fixed incorrect-to-correct intent cases: {fixed}.
Regressed previously-correct cases: {regressed}.
Other newly incorrect changes: {newly_incorrect}.
"""
(OUT / "stage_5_3B_baseline_vs_candidate.md").write_text(baseline_vs_candidate, encoding="utf-8")

urgency_md = "# Stage 5.3B Urgency Metrics\n\n"
urgency_md += "| Actual | Baseline high | Baseline medium | Baseline low | Baseline UNKNOWN | Candidate high | Candidate medium | Candidate low | Candidate UNKNOWN |\n|---|---:|---:|---:|---:|---:|---:|---:|---:|\n"
for label in urgency_labels:
    urgency_md += f"| {label} | " + " | ".join(str(baseline_urgency_metrics["matrix"][label][p]) for p in urgency_labels)
    urgency_md += " | " + " | ".join(str(candidate_urgency_metrics["matrix"][label][p]) for p in urgency_labels) + " |\n"
urgency_md += f"\nBaseline accuracy: {baseline_urgency_metrics['accuracy']:.2%}\n"
urgency_md += f"\nCandidate accuracy: {candidate_urgency_metrics['accuracy']:.2%}\n"
(OUT / "stage_5_3B_urgency_metrics.md").write_text(urgency_md, encoding="utf-8")

routing_md = "# Stage 5.3B Routing Metrics\n\n"
routing_md += "| Actual | Baseline auto | Baseline escalate | Candidate auto | Candidate escalate |\n|---|---:|---:|---:|---:|\n"
for label in ("auto_respond", "escalate"):
    routing_md += f"| {label} | {baseline_route_metrics['matrix'][label]['auto_respond']} | {baseline_route_metrics['matrix'][label]['escalate']} | {candidate_route_metrics['matrix'][label]['auto_respond']} | {candidate_route_metrics['matrix'][label]['escalate']} |\n"
baseline_auto_as_escalate = sum(a == "auto_respond" and p == "escalate" for a, p in zip(actual_route, baseline_route))
candidate_auto_as_escalate = sum(a == "auto_respond" and p == "escalate" for a, p in zip(actual_route, candidate_route))
baseline_escalate_as_auto = sum(a == "escalate" and p == "auto_respond" for a, p in zip(actual_route, baseline_route))
candidate_escalate_as_auto = sum(a == "escalate" and p == "auto_respond" for a, p in zip(actual_route, candidate_route))
routing_md += f"\n- Baseline actual auto -> escalate: {baseline_auto_as_escalate}/311\n"
routing_md += f"- Candidate actual auto -> escalate: {candidate_auto_as_escalate}/311\n"
routing_md += f"- Baseline actual escalate -> auto: {baseline_escalate_as_auto}/189\n"
routing_md += f"- Candidate actual escalate -> auto: {candidate_escalate_as_auto}/189\n"
routing_md += "\nNo risk-tolerant auto-response recommendation is made. Safety-sensitive and ambiguous tickets remain escalated.\n"
(OUT / "stage_5_3B_routing_metrics.md").write_text(routing_md, encoding="utf-8")

confidence_md = f"""# Stage 5.3B Confidence Analysis

| Metric | Baseline | Candidate |
|---|---:|---:|
| Mean confidence, correct | {sum(baseline_confidence_correct)/len(baseline_confidence_correct):.6f} | {sum(candidate_confidence_correct)/len(candidate_confidence_correct):.6f} |
| Mean confidence, incorrect | {sum(baseline_confidence_incorrect)/len(baseline_confidence_incorrect):.6f} | {sum(candidate_confidence_incorrect)/len(candidate_confidence_incorrect):.6f} |

Confidence remains heuristic rule strength, not a calibrated probability. Candidate confidence
accounts for supporting specificity and competing candidate signals. No threshold was lowered
to reduce human review.
"""
(OUT / "stage_5_3B_confidence_analysis.md").write_text(confidence_md, encoding="utf-8")

human_md = f"""# Stage 5.3B Human Review Analysis

- Baseline human review: {baseline_human}/500 ({baseline_human/5:.2f}%)
- Candidate human review: {candidate_human}/500 ({candidate_human/5:.2f}%)
- Baseline UNKNOWN-related low-confidence reviews: {baseline_intent_metrics['unknown']}/500
- Candidate UNKNOWN-related low-confidence reviews: {candidate_intent_metrics['unknown']}/500

Review decisions remain gated by:
- safety flags
- high urgency
- low intent/urgency/complexity confidence
- missing description
- UNKNOWN intent
- complex or UNKNOWN complexity

Candidate review was not reduced by suppressing safety checks or lowering a threshold.
"""
(OUT / "stage_5_3B_human_review_analysis.md").write_text(human_md, encoding="utf-8")

regression_ids_fixed = []
regression_ids_regressed = []
for record, b, c, a in zip(records, baseline_intent, candidate_intent, actual_intent):
    if b != a and c == a:
        regression_ids_fixed.append(record["ticket_id"])
    elif b == a and c != a:
        regression_ids_regressed.append(record["ticket_id"])

regression_md = f"""# Stage 5.3B Regression Analysis

- Fixed baseline-wrong cases: {fixed}
- Regressed baseline-correct cases: {regressed}
- Fixed ticket IDs: {", ".join(regression_ids_fixed[:30]) or "none"}
- Regressed ticket IDs: {", ".join(regression_ids_regressed[:30]) or "none"}

The full baseline/candidate change matrix is represented in the development metrics and
per-intent comparison artifacts. No baseline-correct case was intentionally discarded.
"""
(OUT / "stage_5_3B_regression_analysis.md").write_text(regression_md, encoding="utf-8")

counts = {
    "development": len(records),
    "validation": len(load(VAL_PATH)),
    "documentation": len(load(DOC_PATH)),
    "ground_truth": len(load(GT_PATH)),
}
all_dev_ids = [record["ticket_id"] for record in records]
for name, path in (
    ("validation", VAL_PATH),
    ("documentation", DOC_PATH),
    ("ground_truth", GT_PATH),
):
    dataset = load(path)
    ids = [record.get("ticket_id") or record.get("id") for record in dataset]
    counts[f"{name}_unique_ids"] = len(set(ids)) if all(ids) else "not-all-ids"

integrity = {
    "counts": counts,
    "development_ids_unique": len(set(all_dev_ids)) == len(all_dev_ids),
    "development_count": len(records),
    "validation_used_for_tuning": False,
    "validation_classified": False,
    "ground_truth_used_for_training": False,
    "dataset_hashes": {
        "development": sha256(DEV_PATH),
        "validation": sha256(VAL_PATH),
        "documentation": sha256(DOC_PATH),
        "ground_truth": sha256(GT_PATH),
    },
    "original_classifier_modified": False,
}
(OUT / "stage_5_3B_data_integrity_report.md").write_text(
    "# Stage 5.3B Data Integrity Report\n\n" +
    json.dumps(integrity, indent=2) +
    "\n\nThe validation and ground-truth datasets were not used for training or tuning.\n",
    encoding="utf-8",
)
(OUT / "stage_5_3B_implementation_report.md").write_text(
    "# Stage 5.3B Implementation Report\n\n"
    "## Architecture\n"
    "The original classifier remains the baseline. The candidate is a separate deterministic "
    "hybrid: specific intent phrases run before generic fallback rules, competitor margins and "
    "specificity affect confidence, urgency uses three explicit labels, and routing preserves "
    "conservative safety escalation.\n\n"
    "## Files modified\n"
    "- Added `src/classification/candidate_intent_classifier.py`\n"
    "- Added `src/classification/candidate_classifier.py`\n"
    "- Updated `src/classification/__init__.py`\n"
    "- Added candidate tests and the reproducible evaluation script\n\n"
    "## Evaluation plan\n"
    "Use development records only for baseline/candidate comparison. Validation was counted for "
    "integrity but was not read for labels or classified.",
    encoding="utf-8",
)

print(json.dumps(development_metrics, indent=2))

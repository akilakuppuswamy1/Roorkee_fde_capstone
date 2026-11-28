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
from src.classification.candidate_classifier_b2 import classify_candidate_ticket_b2
from src.classification.classifier import classify_ticket


DEV = ROOT / "data" / "raw" / "development_tickets.json"
VAL = ROOT / "data" / "raw" / "validation_tickets.json"
DOC = ROOT / "data" / "raw" / "documentation.json"
GT = ROOT / "data" / "raw" / "ground_truth_responses.json"
OUT = ROOT / "outputs" / "reports" / "stage_5_3B_2"
OUT.mkdir(parents=True, exist_ok=True)

INTENT_LABELS = (
    "authentication_failure", "account_access", "api_usage_question", "api_key_issue",
    "rate_limit", "billing_query", "quota_or_overage", "deployment_failure",
    "rollback_request", "configuration_help", "sso_configuration", "integration_help",
    "webhook_issue", "performance_degradation", "database_issue", "feature_request",
    "data_export", "data_residency", "compliance_request", "security_incident",
    "onboarding", "unclear_request", "UNKNOWN",
)
URGENCY_LABELS = ("high", "medium", "low", "UNKNOWN")
ROUTE_LABELS = ("auto_respond", "escalate", "UNKNOWN")


def load(path: Path):
    with path.open("r", encoding="utf-8-sig") as handle:
        return json.load(handle)


def metrics(actual: list[str], predicted: list[str], labels: tuple[str, ...]) -> dict:
    matrix = {a: {p: 0 for p in labels} for a in labels}
    for a, p in zip(actual, predicted):
        if a not in matrix:
            continue
        if p not in matrix[a]:
            matrix[a][p] = 0
        matrix[a][p] += 1

    per_class = []
    for label in labels:
        support = sum(a == label for a in actual)
        tp = sum(a == label and p == label for a, p in zip(actual, predicted))
        fp = sum(a != label and p == label for a, p in zip(actual, predicted))
        fn = sum(a == label and p != label for a, p in zip(actual, predicted))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class.append({
            "label": label,
            "support": support,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "correct": tp,
        })
    present = [row for row in per_class if row["support"]]
    correct = sum(a == p for a, p in zip(actual, predicted))
    total = len(actual)
    return {
        "accuracy": correct / total if total else 0.0,
        "correct": correct,
        "incorrect": total - correct,
        "macro_f1": sum(row["f1"] for row in present) / len(present) if present else 0.0,
        "weighted_f1": sum(row["support"] * row["f1"] for row in present) / total if total else 0.0,
        "balanced_accuracy": sum(row["recall"] for row in present) / len(present) if present else 0.0,
        "matrix": matrix,
        "per_class": per_class,
        "unknown": sum(p == "UNKNOWN" for p in predicted),
        "unknown_percentage": sum(p == "UNKNOWN" for p in predicted) / total if total else 0.0,
    }


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


records = load(DEV)
baseline_payload = [classify_ticket(r).model_dump() for r in records]
candidate_b_payload = [classify_candidate_ticket(r).model_dump() for r in records]
candidate_b2_payload = [classify_candidate_ticket_b2(r).model_dump() for r in records]

actual_intent = [r["labels"]["intent"] for r in records]
actual_urgency = [r["labels"]["urgency"] for r in records]
actual_route = [r["labels"]["expected_route"] for r in records]

predictions = {}
for name, payload in (
    ("baseline", baseline_payload),
    ("candidate_b", candidate_b_payload),
    ("candidate_b2", candidate_b2_payload),
):
    predictions[name] = {
        "intent": [p["intent"]["label"] for p in payload],
        "urgency": [p["urgency"]["label"] for p in payload],
        "route": [p["routing"]["destination"] for p in payload],
    }

intent_metrics = {
    name: metrics(actual_intent, pred["intent"], INTENT_LABELS)
    for name, pred in predictions.items()
}
urgency_metrics = {
    name: metrics(actual_urgency, pred["urgency"], URGENCY_LABELS)
    for name, pred in predictions.items()
}
route_metrics = {
    name: metrics(actual_route, pred["route"], ROUTE_LABELS)
    for name, pred in predictions.items()
}

human = {
    name: sum(p["needs_human_review"] for p in payload)
    for name, payload in (
        ("baseline", baseline_payload),
        ("candidate_b", candidate_b_payload),
        ("candidate_b2", candidate_b2_payload),
    )
}

candidate_metrics = {
    "stage": "5.3B.2",
    "dataset": "development_tickets.json",
    "development_count": len(records),
    "validation_used_for_tuning": False,
    "ground_truth_used_for_training": False,
    "intent": {name: {
        "accuracy": m["accuracy"],
        "macro_f1": m["macro_f1"],
        "weighted_f1": m["weighted_f1"],
        "balanced_accuracy": m["balanced_accuracy"],
        "unknown": m["unknown"],
        "unknown_percentage": m["unknown_percentage"],
        "per_class": m["per_class"],
    } for name, m in intent_metrics.items()},
    "urgency": {name: {
        "accuracy": m["accuracy"],
        "macro_f1": m["macro_f1"],
        "weighted_f1": m["weighted_f1"],
        "per_class": m["per_class"],
        "confusion_matrix": m["matrix"],
    } for name, m in urgency_metrics.items()},
    "routing": {name: {
        "accuracy": m["accuracy"],
        "macro_f1": m["macro_f1"],
        "weighted_f1": m["weighted_f1"],
        "per_class": m["per_class"],
        "confusion_matrix": m["matrix"],
    } for name, m in route_metrics.items()},
    "human_review": {
        name: {"count": count, "percentage": count / len(records)}
        for name, count in human.items()
    },
}
(OUT / "stage_5_3B_2_candidate_metrics.json").write_text(
    json.dumps(candidate_metrics, indent=2) + "\n", encoding="utf-8"
)

def write_matrix_csv(path: Path, matrix: dict, labels: tuple[str, ...]):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["actual"] + list(labels))
        for label in labels:
            writer.writerow([label] + [matrix[label].get(p, 0) for p in labels])

write_matrix_csv(OUT / "stage_5_3B_2_regression_comparison.csv", {
    "baseline_to_b": {},
}, ("baseline_to_b",))

# Replace the placeholder with the requested regression transition matrix and detail.
with (OUT / "stage_5_3B_2_regression_comparison.csv").open("w", newline="", encoding="utf-8") as handle:
    writer = csv.DictWriter(handle, fieldnames=[
        "ticket_id", "actual_intent", "actual_urgency", "actual_route",
        "baseline_intent", "candidate_b_intent", "candidate_b2_intent",
        "baseline_urgency", "candidate_b_urgency", "candidate_b2_urgency",
        "baseline_route", "candidate_b_route", "candidate_b2_route",
        "baseline_to_b_intent", "b_to_b2_intent",
        "baseline_to_b_urgency", "b_to_b2_urgency",
        "baseline_to_b_route", "b_to_b2_route",
    ])
    writer.writeheader()
    for i, r in enumerate(records):
        bid = r["ticket_id"]
        bi, bc, b2i = predictions["baseline"]["intent"][i], predictions["candidate_b"]["intent"][i], predictions["candidate_b2"]["intent"][i]
        bu, bcu, b2u = predictions["baseline"]["urgency"][i], predictions["candidate_b"]["urgency"][i], predictions["candidate_b2"]["urgency"][i]
        br, bcr, b2r = predictions["baseline"]["route"][i], predictions["candidate_b"]["route"][i], predictions["candidate_b2"]["route"][i]
        ai, au, ar = actual_intent[i], actual_urgency[i], actual_route[i]
        def transition(a, b):
            if a == b:
                return "unchanged"
            if a == ai and b != ai:
                return "regression"
            if a != ai and b == ai:
                return "improvement"
            return "changed_incorrect"
        def trans_dim(a, b, actual):
            if a == b:
                return "unchanged"
            if a == actual and b != actual:
                return "regression"
            if a != actual and b == actual:
                return "improvement"
            return "changed_incorrect"
        writer.writerow({
            "ticket_id": bid,
            "actual_intent": ai, "actual_urgency": au, "actual_route": ar,
            "baseline_intent": bi, "candidate_b_intent": bc, "candidate_b2_intent": b2i,
            "baseline_urgency": bu, "candidate_b_urgency": bcu, "candidate_b2_urgency": b2u,
            "baseline_route": br, "candidate_b_route": bcr, "candidate_b2_route": b2r,
            "baseline_to_b_intent": trans_dim(bi, bc, ai),
            "b_to_b2_intent": trans_dim(bc, b2i, ai),
            "baseline_to_b_urgency": trans_dim(bu, bcu, au),
            "b_to_b2_urgency": trans_dim(bcu, b2u, au),
            "baseline_to_b_route": trans_dim(br, bcr, ar),
            "b_to_b2_route": trans_dim(bcr, b2r, ar),
        })

def write_per_class_markdown(title: str, metric: dict, labels: tuple[str, ...]) -> str:
    text = f"# {title}\n\n"
    text += "| Label | Support | Precision | Recall | F1 |\n|---|---:|---:|---:|---:|\n"
    by_label = {row["label"]: row for row in metric["per_class"]}
    for label in labels:
        row = by_label[label]
        text += f"| {label} | {row['support']} | {row['precision']:.6f} | {row['recall']:.6f} | {row['f1']:.6f} |\n"
    text += "\n"
    return text

(OUT / "stage_5_3B_2_intent_metrics.md").write_text(
    "# Stage 5.3B.2 Intent Metrics\n\n"
    + "\n".join(
        f"## {name}\n\n- Accuracy: {m['accuracy']:.6f}\n- Macro F1: {m['macro_f1']:.6f}\n"
        f"- Weighted F1: {m['weighted_f1']:.6f}\n- Balanced accuracy: {m['balanced_accuracy']:.6f}\n"
        f"- UNKNOWN: {m['unknown']} ({m['unknown_percentage']:.2%})\n\n"
        + write_per_class_markdown("Per-class metrics", m, INTENT_LABELS).split("\n\n", 1)[1]
        for name, m in intent_metrics.items()
    )
    + f"\n## Human review\n\n"
    + "\n".join(f"- {name}: {count} ({count / len(records):.2%})" for name, count in human.items())
    + "\n",
    encoding="utf-8",
)

for dimension, metric_map, labels, filename in (
    ("Urgency", urgency_metrics, URGENCY_LABELS, "stage_5_3B_2_urgency_metrics.md"),
    ("Routing", route_metrics, ROUTE_LABELS, "stage_5_3B_2_routing_metrics.md"),
):
    text = f"# Stage 5.3B.2 {dimension} Metrics\n\n"
    for name, m in metric_map.items():
        text += f"## {name}\n\n- Accuracy: {m['accuracy']:.6f}\n"
        text += "| Actual | " + " | ".join(labels) + " |\n"
        text += "|---|" + "|".join("---:" for _ in labels) + "|\n"
        for actual in labels:
            text += "| " + actual + " | " + " | ".join(str(m["matrix"][actual].get(p, 0)) for p in labels) + " |\n"
        text += "\n" + write_per_class_markdown("Per-class metrics", m, labels).split("\n\n", 1)[1] + "\n"
    (OUT / filename).write_text(text, encoding="utf-8")

# Regression summaries
with (OUT / "stage_5_3B_2_regression_comparison.csv").open("r", encoding="utf-8") as handle:
    rows = list(csv.DictReader(handle))

def count_transitions(field: str, value: str) -> int:
    return sum(row[field] == value for row in rows)

regression_lines = []
for dim, fields in (
    ("Intent", ("baseline_to_b_intent", "b_to_b2_intent")),
    ("Urgency", ("baseline_to_b_urgency", "b_to_b2_urgency")),
    ("Routing", ("baseline_to_b_route", "b_to_b2_route")),
):
    for field in fields:
        regression_lines.append(
            f"- {dim} {field}: improvements={count_transitions(field, 'improvement')}, "
            f"regressions={count_transitions(field, 'regression')}, "
            f"unchanged={count_transitions(field, 'unchanged')}, "
            f"changed incorrect={count_transitions(field, 'changed_incorrect')}"
        )

intent_by_label = Counter()
for row in rows:
    if row["b_to_b2_intent"] == "regression":
        intent_by_label[row["actual_intent"]] += 1

(OUT / "stage_5_3B_2_regression_analysis.md").write_text(
    "# Stage 5.3B.2 Regression Analysis\n\n"
    "## Transition counts\n\n"
    + "\n".join(regression_lines)
    + "\n\n## Candidate B.2 intent regressions by actual label\n\n"
    + "\n".join(f"- {label}: {count}" for label, count in sorted(intent_by_label.items()))
    + "\n\n## Interpretation\n\n"
    "The Candidate B.2 rules are additive and targeted; no ticket IDs are hardcoded. "
    "Candidate B remains recoverable, and the comparison is computed from development predictions only.\n",
    encoding="utf-8",
)

integrity = {
    "counts": {
        "development": len(records),
        "validation": len(load(VAL)),
        "documentation": len(load(DOC)),
        "ground_truth_responses": len(load(GT)),
    },
    "development_ticket_ids_unique": len({r["ticket_id"] for r in records}) == len(records),
    "dataset_hashes": {name: sha256(path) for name, path in (
        ("development", DEV), ("validation", VAL), ("documentation", DOC), ("ground_truth", GT),
    )},
    "validation_used_for_tuning": False,
    "validation_classified": False,
    "ground_truth_used_for_training": False,
    "candidate_b_modified": False,
}
(OUT / "stage_5_3B_2_data_integrity.md").write_text(
    "# Stage 5.3B.2 Data Integrity\n\n"
    + json.dumps(integrity, indent=2)
    + "\n\nValidation data was only counted for integrity; it was not opened for tuning or classified. "
    "Ground-truth responses were not used for classifier training or rule creation.\n",
    encoding="utf-8",
)

(OUT / "stage_5_3B_2_changed_files.md").write_text(
    "# Stage 5.3B.2 Changed Files\n\n"
    "- Preserved Candidate B: `src/classification/candidate_classifier_candidate_b.py`\n"
    "- Preserved Candidate B intent implementation: `src/classification/candidate_intent_classifier_candidate_b.py`\n"
    "- Added Candidate B.2 classifier: `src/classification/candidate_classifier_b2.py`\n"
    "- Added Candidate B.2 intent classifier: `src/classification/candidate_intent_classifier_b2.py`\n"
    "- Added B.2 tests: `tests/unit/test_candidate_classification.py`\n"
    "- Added reproducible evaluator: `scripts/stage_5_3B2_evaluate.py`\n"
    "- Generated this report directory without modifying prior reports.\n",
    encoding="utf-8",
)

print(json.dumps(candidate_metrics, indent=2))

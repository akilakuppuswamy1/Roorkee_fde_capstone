"""Versioned offline measurement. Run: python -B -m src.evaluation.harness --help.

This module observes frozen components. It never imports a live provider, changes
thresholds or reads reference answers into runtime inputs.
"""
from dataclasses import asdict, dataclass
from datetime import datetime, timezone, timedelta
from hashlib import sha256
import argparse
import csv
from importlib.metadata import version
import json
from math import isfinite
from pathlib import Path
import re
import subprocess
import sys
from time import perf_counter
from uuid import uuid4

from src.orchestrator import TicketOrchestrator, ProcessingResult
from src.retrieval import Retriever
from src.retrieval.threshold import RETRIEVAL_MIN_SCORE
from src.generation.generator import GroundedGenerator, OfflineMockProvider, PRIVATE_OR_INSTRUCTION
from src.generation.contracts import DEFAULT_MODEL, PROMPT_VERSION
from src.generation.eligibility import POLICY_VERSION
from .data import (EvaluationDataError, TAXONOMIES, file_hash, inspect_records,
    runtime_ticket, load_array, dataset_quality, overlap_analysis, reference_coverage, text_key)
from .decision_log import DecisionLogError, write_decision_log
from .metrics import aggregate, NOT_MEASURABLE

ROOT = Path(__file__).resolve().parents[2]
HARNESS_VERSION = "S5-EVAL-01 v1.0"
INDIA = timezone(timedelta(hours=5, minutes=30))


def resolve_project_path(value):
    """Resolve explicit paths from the project root, not process-local assumptions."""
    if value is None:
        return None
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = ROOT / path
    return path.resolve(strict=False)


def canonical_hash(value):
    return sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest()


@dataclass(frozen=True)
class EvaluationConfig:
    dataset_role: str
    output: str
    input: str | None = None
    documentation: str | None = None
    mode: str = "offline-observational"
    contamination_reference: str | None = None
    ground_truth: str | None = None
    expected_input_sha256: str | None = None
    expected_documentation_sha256: str | None = None

    def validate(self):
        if self.dataset_role not in {"development", "validation", "external", "synthetic"}:
            raise EvaluationDataError("INVALID_DATASET_ROLE")
        if self.mode not in {"offline-observational", "offline-mock-scenarios"}:
            raise EvaluationDataError("LIVE_PROVIDER_MODE_FORBIDDEN")
        if self.mode == "offline-mock-scenarios":
            if self.dataset_role != "synthetic" or any((self.input, self.documentation, self.ground_truth, self.contamination_reference)):
                raise EvaluationDataError("MOCK_REVIEW_RESTRICTED_TO_FIXED_SYNTHETIC_FIXTURES")
        elif not self.input or not self.documentation:
            raise EvaluationDataError("INPUT_AND_DOCUMENTATION_REQUIRED")
        if self.dataset_role == "validation" and not self.contamination_reference:
            raise EvaluationDataError("VALIDATION_REQUIRES_CONTAMINATION_REFERENCE")
        for path in (self.input, self.documentation, self.contamination_reference):
            if path and resolve_project_path(path).name.lower() == "ground_truth_responses.json":
                raise EvaluationDataError("REFERENCE_DATA_FORBIDDEN_AS_RUNTIME_INPUT")
        for label, path in (("input", self.input), ("documentation", self.documentation),
                            ("contamination_reference", self.contamination_reference),
                            ("ground_truth", self.ground_truth)):
            if path:
                resolved = resolve_project_path(path)
                if not resolved.exists():
                    raise EvaluationDataError(f"{label.upper()}_DATASET_NOT_FOUND: {resolved}")
                if not resolved.is_file():
                    raise EvaluationDataError(f"{label.upper()}_DATASET_NOT_A_FILE: {resolved}")
        output = resolve_project_path(self.output)
        forbidden = [resolve_project_path(p) for p in ("src", "tests", "data", "config", "prompts", ".venv", "scripts", ".git")]
        if any(output == p or p in output.parents for p in forbidden):
            raise EvaluationDataError(f"PROTECTED_OUTPUT_DESTINATION: {output}")


def source_manifest():
    paths = []
    for directory in ("src", "config", "prompts"):
        paths.extend(p for p in (ROOT / directory).rglob("*") if p.is_file() and "__pycache__" not in p.parts)
    paths.extend([ROOT / "requirements.txt", ROOT / "config/retrieval_calibration_record_v1.json"])
    return {p.relative_to(ROOT).as_posix(): file_hash(p) for p in sorted(paths)}


def git_state():
    if not (ROOT / ".git").exists():
        return dict(commit=None, working_tree="UNAVAILABLE: workspace is not a Git repository")
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
        status = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True, check=True).stdout
        return dict(commit=commit, working_tree=status.splitlines())
    except Exception:
        return dict(commit=None, working_tree="UNAVAILABLE: Git inspection failed")


def ranking_probe(retriever, query, expected_ids):
    result = retriever.retrieve(query)
    invalid, provenance = 0, 0
    for evidence in result.candidates:
        original = retriever.get_evidence(evidence.evidence_id)
        if original is None or original.text != evidence.passage_text or original.source_document_id != evidence.source_document_id:
            invalid += 1
        if original is None or original.provenance != evidence.provenance:
            provenance += 1
    for evidence in result.evidence:
        if evidence not in result.candidates or not isfinite(evidence.score) or evidence.score < 28.58:
            invalid += 1
    if result.threshold != 28.58 or result.threshold_calibrated is not True:
        invalid += 1
    expected = set(expected_ids)
    ranks = [e.rank for e in result.candidates if e.source_document_id in expected]
    output = dict(status="OK", reason=result.reason.value, evidence_ids=[e.evidence_id for e in result.evidence],
        top1_score=result.top1_score, qualified_scores=[e.score for e in result.evidence],
        first_relevant_rank=min(ranks) if ranks else None, invalid_evidence=invalid, provenance_failures=provenance,
        qualified_relevant_hit=any(e.source_document_id in expected for e in result.evidence),
        candidates=[dict(evidence_id=e.evidence_id, doc_id=e.source_document_id, rank=e.rank,
            score=e.score, threshold_decision=e.threshold_decision.value,
            content_sha256=e.provenance.content_sha256 if e.provenance else None) for e in result.candidates])
    for k in (1, 3, 5):
        found = {e.source_document_id for e in result.candidates if e.rank <= k} & expected
        output[f"recall_at_{k}"] = len(found) / len(expected) if expected else None
    return output


def _empty_row(index, record, finding, mode):
    identifier = record.get("ticket_id") if isinstance(record, dict) else None
    historical = record.get("history", {}) if isinstance(record, dict) else {}
    historical = historical if isinstance(historical, dict) else {}
    historical = {k: v for k, v in historical.items() if k in {"first_contact_resolution", "resolution_time_minutes", "csat_rating", "escalated", "repeat_contact"}
                  and isinstance(v, (int, float, bool)) and isfinite(v)}
    def segment(field, allowed):
        value = record.get(field) if isinstance(record, dict) else None
        return value if value in allowed else "UNKNOWN_OR_MISSING"
    body = record.get("body", "") if isinstance(record, dict) else ""
    length = len(body) if isinstance(body, str) else 0
    return dict(source_index=index, ticket_id=identifier if isinstance(identifier, str) else None,
        **finding, mode=mode, evaluation_status="OK", evaluation_error=None,
        prediction={}, confidence={}, classifier_human_review=None, mandatory_classification_veto=False,
        runtime_retrieval_status="NOT_RUN", runtime_evidence_ids=[], processing_failure_category=None,
        processing_reasons=[], safety_status="ESCALATE", eligibility_state="NOT_EVALUATED",
        eligibility_reasons=[], preflight_permitted=False, generation_status="BLOCKED",
        generation_reason=None, generation_attempts=0, provider_error_category=None,
        validation_status="NOT_RUN", human_review_required=True, citations=[],
        unresolved_citations=0, outbound_regex_detection=False, ranking_probe=dict(status="NOT_RUN"),
        historical=historical,
        segments=dict(channel=segment("channel", {"email", "chat", "docs_comment", "forum"}),
            customer_tier=segment("customer_tier", {"enterprise", "business", "standard"}),
            language_fluency=segment("language_fluency", {"fluent", "non_fluent"}),
            length_bucket="short_lt200" if length < 200 else "medium_200_999" if length < 1000 else "long_ge1000"),
        system_seconds=0.0, evaluation_seconds=0.0)


def evaluate_records(records, documents, *, mode="offline-observational"):
    retriever = Retriever(documents)
    if RETRIEVAL_MIN_SCORE != 28.58 or retriever.threshold != 28.58:
        raise EvaluationDataError("FROZEN_THRESHOLD_MISMATCH")
    findings = inspect_records(records, {p.source_document_id for p in retriever.passages})
    orchestrator = TicketOrchestrator(retriever)
    rows = []
    for index, (record, finding) in enumerate(zip(records, findings)):
        start = perf_counter()
        row = _empty_row(index, record, finding, mode)
        try:
            if finding["input_errors"]:
                row.update(eligibility_state="HUMAN_ESCALATION_REQUIRED",
                    eligibility_reasons=list(finding["input_errors"]), generation_reason="INVALID_INPUT",
                    processing_failure_category="input_validation_error")
            else:
                ticket = runtime_ticket(record)
                current = orchestrator
                if mode == "offline-mock-scenarios":
                    from .scenarios import NAMES
                    if NAMES[index] == "no_evidence":
                        current = TicketOrchestrator(Retriever([]))
                processing, context = current.process_ticket_with_context(ticket)
                c = context.classification
                if c is not None:
                    row["prediction"] = dict(intent=c.intent.label, urgency=c.urgency.label, routing=c.routing.destination)
                    row["confidence"] = dict(intent=c.intent.confidence, urgency=c.urgency.confidence, routing=c.routing.confidence,
                                             complexity=c.complexity.confidence)
                    row["classifier_human_review"] = c.needs_human_review
                    row["mandatory_classification_veto"] = bool(c.needs_human_review or c.safety_flags
                        or c.routing.destination != "auto_respond" or c.urgency.label == "high"
                        or any(d.label == "UNKNOWN" for d in (c.intent, c.urgency, c.complexity)))
                row.update(runtime_retrieval_status=processing.retrieval_status,
                    runtime_evidence_ids=processing.evidence_ids, processing_reasons=processing.review_reason,
                    processing_failure_category=processing.failure_category, safety_status=processing.safety_status)
                provider, ingress, review = OfflineMockProvider(), None, None
                if mode == "offline-mock-scenarios":
                    from .scenarios import provider_for, test_review_for
                    provider = provider_for(index)
                    ingress, review = test_review_for(index, ticket, context)
                generated = GroundedGenerator(provider).generate_reviewed(ticket, context, ingress=ingress, review=review)
                g, d = generated.generation, generated.decision
                row.update(eligibility_state=d.state.value, eligibility_reasons=list(d.reason_codes),
                    preflight_permitted=provider.calls == 1, generation_status=g.generation_status,
                    generation_reason=g.abstention_reason, generation_attempts=provider.calls,
                    provider_error_category=g.provider_error_category, validation_status=g.validation_status,
                    human_review_required=g.human_review_required and processing.human_review_required and d.human_review_required,
                    citations=g.citations, unresolved_citations=sum(current.retriever.get_evidence(i) is None or i not in processing.evidence_ids for i in g.citations),
                    outbound_regex_detection=bool(g.response_text and PRIVATE_OR_INSTRUCTION.search(g.response_text)))
                row["system_seconds"] = perf_counter() - start
                if processing.failure_category:
                    row.update(evaluation_status="FAILED", evaluation_error="FROZEN_COMPONENT_FAILURE")
                if context.normalized is not None:
                    query = "\n".join(x for x in (context.normalized["subject"], context.normalized["description"]) if x)
                    row["ranking_probe"] = ranking_probe(retriever, query, finding["expected_doc_ids"])
        except Exception:
            row.update(evaluation_status="FAILED", evaluation_error="TICKET_EVALUATION_FAILURE",
                       eligibility_state="PROCESSING_FAILURE", generation_status="FAILED")
            # Unknown probe result never looks like successful no-evidence.
            row["ranking_probe"] = dict(status="FAILED")
        row["evaluation_seconds"] = perf_counter() - start
        rows.append(row)
    return rows


def deterministic_payload(rows, metrics):
    # Wall-clock measurements and per-run identifiers are intentionally excluded.
    stable_rows = [{k: v for k, v in row.items() if k not in {"system_seconds", "evaluation_seconds"}} for row in rows]
    stable_metrics = {k: v for k, v in metrics.items() if k != "latency"}
    return dict(rows=stable_rows, metrics=stable_metrics)


def write_json(path, value):
    with Path(path).open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(value, handle, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)
        handle.write("\n")


def _summary(metrics, metadata):
    lines = ["# Evaluation run", "", f"Run: {metadata['run_id']}; {metadata['timestamp_asia_calcutta']}", "",
        f"Dataset: {metadata['config']['dataset_role']}; mode: {metadata['config']['mode']}", "",
        "Validation, if selected, is development-contaminated validation. No validation subset is an unbiased holdout estimate.", "",
        "| Measure | Value |", "|---|---:|", f"| Input/accounted samples | {metrics['samples']} |",
        f"| Invalid input | {metrics['invalid_inputs']} |", f"| Evaluation failures | {metrics['evaluation_failures']} |"]
    for dimension in TAXONOMIES:
        lines.extend([f"| {dimension} evaluated | {metrics[dimension]['evaluated']} |",
                      f"| {dimension} accuracy | {metrics[dimension]['accuracy']} |",
                      f"| {dimension} macro F1 | {metrics[dimension]['macro_f1']} |"])
    lines.extend([f"| Ranking qualified hit rate | {metrics['retrieval']['qualified_document_hit_rate']} |",
                  f"| Runtime evidence found | {metrics['retrieval']['runtime_qualified']} |",
                  f"| Generation attempts | {metrics['generation']['attempts']} |",
                  f"| Validated drafts | {metrics['generation']['successful_drafts']} |", "",
                  "MOCK-GENERATED scenarios measure fixed fixtures, not real LLM quality. Dataset observation supplies no human approval.", "",
                  "Hallucination, semantic citation accuracy, current business outcomes, production availability, production decision logging and group resolution quality: " + NOT_MEASURABLE,
                  "", "Local latency includes frozen processing and offline preflight; it is not live end-to-end reply latency.", "",
                  "All drafts require human review; no sending or account actions exist. Full denominators, per-class metrics, matrices, ranking candidates and failure reasons are in metrics.json/results.jsonl.", ""])
    return "\n".join(lines)


def run_evaluation(config, *, run_id=None, command=None):
    config.validate()
    now = datetime.now(timezone.utc)
    run_id = run_id or now.strftime("%Y%m%dT%H%M%S") + "-" + uuid4().hex[:10]
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,100}", run_id):
        raise EvaluationDataError("INVALID_RUN_ID")
    output_root = resolve_project_path(config.output)
    try:
        output_root.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise EvaluationDataError(f"OUTPUT_DIRECTORY_CREATE_FAILED: {exc}") from None
    destination = output_root / run_id
    if destination.exists():
        raise EvaluationDataError(f"RUN_OUTPUT_ALREADY_EXISTS: {destination}")
    destination.mkdir(parents=True, exist_ok=False)
    files = source_manifest()
    metadata = dict(run_id=run_id, timestamp_utc=now.isoformat(), timestamp_asia_calcutta=now.astimezone(INDIA).isoformat(),
        harness_version=HARNESS_VERSION, config=asdict(config), configuration_sha256=canonical_hash(asdict(config)),
        python=sys.version, dependencies={n: version(n) for n in ("pydantic", "pytest", "pluggy")},
        git=git_state(), execution_command=command or [sys.executable, *sys.argv], random_seed="NOT APPLICABLE: no randomized sampling or model",
        classifier="Candidate B.2 0.2.2", retrieval="frozen lexical BM25; exact file hashes in frozen_manifest.json",
        retrieval_threshold=RETRIEVAL_MIN_SCORE, prompt_version=PROMPT_VERSION, model=DEFAULT_MODEL,
        eligibility_policy=POLICY_VERSION, frozen_manifest_sha256=canonical_hash(files),
        hidden_set_run="NOT RUN; external files, if supplied, require owner-provided role/provenance")
    write_json(destination / "frozen_manifest.json", files)
    rows, metrics, error, exit_status = [], None, None, 0
    try:
        if config.mode == "offline-mock-scenarios":
            from .scenarios import fixtures
            records, documents = fixtures()
            metadata["inputs"] = dict(tickets=canonical_hash(records), documentation=canonical_hash(documents),
                                      identifiers="fixed synthetic fixture set S5-SYNTH v1.0")
        else:
            input_path = resolve_project_path(config.input)
            documentation_path = resolve_project_path(config.documentation)
            records, documents = load_array(input_path), load_array(documentation_path)
            metadata["inputs"] = dict(tickets=file_hash(input_path), documentation=file_hash(documentation_path),
                                      ticket_path=str(input_path), documentation_path=str(documentation_path))
            for actual, expected in ((metadata["inputs"]["tickets"], config.expected_input_sha256),
                                      (metadata["inputs"]["documentation"], config.expected_documentation_sha256)):
                if expected and actual.lower() != expected.lower():
                    raise EvaluationDataError("DATASET_HASH_MISMATCH")
        metadata["input_count"] = len(records)
        quality = dataset_quality(records)
        reference = None
        if config.contamination_reference:
            reference = load_array(config.contamination_reference)
            quality["reference_quality"] = dataset_quality(reference)
            quality["overlap"] = overlap_analysis(records, reference)
            metadata["inputs"]["contamination_reference"] = file_hash(config.contamination_reference)
        if config.ground_truth:
            quality["ground_truth_coverage_only"] = reference_coverage(config.ground_truth, records)
            metadata["inputs"]["ground_truth"] = file_hash(config.ground_truth)
        write_json(destination / "dataset_integrity.json", quality)
        # Dataset role is asserted by configuration, not guessed from filenames.
        metadata["data_interpretation"] = ("development-contaminated validation; smoke/descriptive only" if config.dataset_role == "validation"
            else "development descriptive; not an unbiased estimate" if config.dataset_role == "development"
            else "synthetic fixture measurement only" if config.dataset_role == "synthetic" else "external role declared; provenance not independently verified")
        rows = evaluate_records(records, documents, mode=config.mode)
        decision_log_path = destination / "decisions.jsonl"
        try:
            reconciliation = write_decision_log(decision_log_path, run_id, rows, records)
            metadata["decision_log"] = dict(
                path=str(decision_log_path),
                reconciliation=reconciliation,
            )
            write_json(destination / "decision_reconciliation.json", reconciliation)
        except DecisionLogError as exc:
            error = str(exc)
            exit_status = 1
            metadata["decision_log"] = dict(
                path=str(decision_log_path),
                reconciliation=dict(
                    schema_version="fde-decision-log-v2",
                    run_id=run_id,
                    input_records=len(records),
                    logged_records=0,
                    unique_decision_ids=0,
                    reconciled=False,
                    log_path=str(decision_log_path),
                ),
                error=error,
            )
        metrics = aggregate(rows, TAXONOMIES)
        if config.dataset_role == "validation":
            keys = {text_key(r) for r in reference if text_key(r) is not None}
            subset = [row for row, record in zip(rows, records) if text_key(record) not in keys]
            write_json(destination / "non_overlap_metrics.json", aggregate(subset, TAXONOMIES))
            write_json(destination / "non_overlap_indices.json", [r["source_index"] for r in subset])
            metadata["non_overlap_validation_count"] = len(subset)
        if metrics["invalid_inputs"] or metrics["evaluation_failures"]:
            exit_status = 2
        if source_manifest() != files:
            raise EvaluationDataError("FROZEN_SOURCE_CHANGED_DURING_RUN")
        if config.input and file_hash(config.input) != metadata["inputs"]["tickets"]:
            raise EvaluationDataError("DATASET_CHANGED_DURING_RUN")
        if config.documentation and file_hash(config.documentation) != metadata["inputs"]["documentation"]:
            raise EvaluationDataError("DOCUMENTATION_CHANGED_DURING_RUN")
    except Exception as exc:
        error = str(exc) if isinstance(exc, EvaluationDataError) else "EVALUATION_SETUP_OR_AGGREGATION_FAILURE"
        exit_status = 1
    metadata.update(exit_status=exit_status, error=error, accounted_count=len(rows),
        execution_status="FAILED" if error else "COMPLETED_WITH_SAMPLE_ERRORS" if exit_status else "COMPLETED")
    with (destination / "results.jsonl").open("x", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n")
    with (destination / "per_ticket.csv").open("x", encoding="utf-8", newline="") as handle:
        columns = ["source_index", "ticket_id", "evaluation_status", "processing_failure_category", "safety_status", "eligibility_state", "generation_status", "generation_attempts", "human_review_required"]
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    if metrics is not None:
        write_json(destination / "metrics.json", metrics)
        stable = deterministic_payload(rows, metrics)
        metadata["deterministic_payload_sha256"] = canonical_hash(stable)
        write_json(destination / "deterministic_payload.json", stable)
        with (destination / "summary.md").open("x", encoding="utf-8") as handle:
            handle.write(_summary(metrics, metadata))
    else:
        with (destination / "summary.md").open("x", encoding="utf-8") as handle:
            handle.write("# Evaluation failed\n\n" + error + "\nNo successful measurement claimed.\n")
    write_json(destination / "run_metadata.json", metadata)
    return destination, metadata


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Run the existing frozen evaluation harness without modifying datasets or protected components.",
        epilog="Examples:\n"
               "  python -m src.evaluation.harness --synthetic --output outputs/evaluation\n"
               "  python -m src.evaluation.harness --input data/raw/validation_tickets.json --documentation data/raw/documentation.json --dataset-role validation --contamination-reference data/raw/development_tickets.json --output outputs/evaluation",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", help="EvaluationConfig JSON; explicit CLI values override matching fields")
    parser.add_argument("--synthetic", action="store_true",
                        help="Use fixed built-in synthetic fixtures; do not supply dataset paths")
    for name in ("input", "output", "dataset-role", "documentation", "mode", "contamination-reference", "ground-truth", "expected-input-sha256", "expected-documentation-sha256"):
        parser.add_argument("--" + name)
    parser.add_argument("--run-id", help="Optional reproducible run identifier")
    args = vars(parser.parse_args(argv))
    config_path, run_id, synthetic = args.pop("config"), args.pop("run_id"), args.pop("synthetic")
    try:
        resolved_config = resolve_project_path(config_path) if config_path else None
        if resolved_config and not resolved_config.is_file():
            raise EvaluationDataError(f"CONFIG_NOT_FOUND: {resolved_config}")
        payload = json.loads(resolved_config.read_text(encoding="utf-8-sig")) if resolved_config else {}
        if not isinstance(payload, dict):
            raise EvaluationDataError("CONFIG_NOT_OBJECT")
        payload.update({key: value for key, value in args.items() if value is not None})
        if synthetic:
            payload.update(mode="offline-mock-scenarios", dataset_role="synthetic")
            payload.update(input=None, documentation=None, contamination_reference=None, ground_truth=None)
        config = EvaluationConfig(**payload)
        destination, metadata = run_evaluation(config, run_id=run_id)
        print(json.dumps(dict(output=str(destination), exit_status=metadata["exit_status"],
                              error=metadata["error"], samples=metadata.get("input_count"))))
        return metadata["exit_status"]
    except EvaluationDataError as exc:
        print(json.dumps(dict(error=str(exc), exit_status=1)))
        return 1
    except (OSError, json.JSONDecodeError) as exc:
        print(json.dumps(dict(error=f"CONFIG_OR_DATASET_READ_ERROR: {exc}", exit_status=1)))
        return 1
    except Exception as exc:
        print(json.dumps(dict(error=f"EVALUATION_SETUP_FAILED: {type(exc).__name__}", exit_status=1)))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

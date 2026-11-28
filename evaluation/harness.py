"""Unattended end-to-end evaluation harness.

    python -m evaluation.harness --input data/raw/validation_tickets.json --output evaluation/results/

Processes every ticket in --input (any count), never stops on a bad ticket,
writes one decision per ticket, then writes the metrics report. Exit code 0
when every input ticket is accounted for in both results and decision log.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from src.pipeline.metrics import compute
from src.pipeline.env import load_dotenv

load_dotenv()
from src.pipeline.pipeline import SupportPipeline


def load_records(path: Path):
    raw = path.read_bytes().decode("utf-8", errors="replace")
    data = json.loads(raw)
    if isinstance(data, dict):  # accept {"tickets": [...]} too
        data = next((v for v in data.values() if isinstance(v, list)), [data])
    if not isinstance(data, list):
        data = [data]
    return data, hashlib.sha256(raw.encode("utf-8")).hexdigest()


def render_markdown(m, meta):
    v, b, t, g = m["volume"], m["business"], m["technical"], m["governance"]
    lines = [f"# Metrics report — {meta['run_id']}", "",
             f"Input: `{meta['input']}` (sha256 {meta['input_sha256'][:12]}…), {meta['started_at']}", "",
             "## Volume", "", "| Measure | Value |", "|---|---:|"]
    lines += [f"| {k.replace('_', ' ')} | {val} |" for k, val in v.items()]
    lines += ["", "## Business", "", "| Measure | System | Human baseline (history) |", "|---|---:|---:|",
              f"| First contact resolution | {b['first_contact_resolution_rate']} | {b['baseline_human_history']['first_contact_resolution_rate']} |",
              f"| Escalation rate | {b['escalation_rate']} | {b['baseline_human_history']['escalation_rate']} |",
              f"| Response time, median | {b['response_time_all_tickets_ms']['median']} ms | {b['baseline_human_history']['resolution_minutes_median']} min (resolution) |",
              f"| Response time, mean | {b['response_time_all_tickets_ms']['mean']} ms | {b['baseline_human_history']['resolution_minutes_mean']} min (resolution) |",
              "", f"FCR definition: {b['first_contact_resolution_definition']}.", "", "## Technical", ""]
    lines.append(f"Latency p50 {t['latency_ms']['p50']} ms, p95 {t['latency_ms']['p95']} ms.")
    if "intent" in t:
        lines += [f"Intent accuracy {t['intent']['accuracy']} (macro F1 {t['intent']['macro_f1']}), "
                  f"urgency accuracy {t['urgency']['accuracy']}, routing accuracy {t['routing']['accuracy']}, "
                  f"intent calibration ECE {t['intent_calibration_ece']}.",
                  f"Retrieval hit@1 {t['retrieval']['hit_rate_at_1']}, hit@3 {t['retrieval']['hit_rate_at_3']}, qualified hit rate {t['retrieval']['qualified_hit_rate']}. "
                  f"Citation accuracy on auto answers {t['citation_accuracy']}. Auto answers on must-not-auto-respond tickets: {t['unsafe_auto_answers']}.",
                  "", "Routing confusion (expected->actual): " + ", ".join(f"{k}: {c}" for k, c in t["routing"]["confusion"].items()), "",
                  "### Intent precision / recall per class", "", "| Intent | Precision | Recall | Support |", "|---|---:|---:|---:|"]
        lines += [f"| {c} | {x['precision']} | {x['recall']} | {x['support']} |" for c, x in t["intent"]["per_class"].items()]
        lines += ["", "### Urgency precision / recall per class", "", "| Urgency | Precision | Recall | Support |", "|---|---:|---:|---:|"]
        lines += [f"| {c} | {x['precision']} | {x['recall']} | {x['support']} |" for c, x in t["urgency"]["per_class"].items()]
    lines += ["", "## Governance", "", f"Decisions logged: {g['decisions_logged']} of {v['tickets_processed']} processed (reconciled: {meta['reconciled']}).",
              f"Guardrail activations: {g['guardrail_activations_by_type'] or 'none'}.",
              f"Private data detections: {g['private_data_detections']} {g['private_data_types'] or ''}.",
              f"Routing rules fired: {g['routing_rules_fired']}.", f"Generation modes: {g['generation_modes']}; provider errors: {g['provider_errors'] or 'none'}.",
              "", "## Knowledge gaps (for the technical writer)", "",
              f"{m['knowledge_gaps']['tickets']} tickets had no suitable documentation; by intent: {m['knowledge_gaps']['by_intent'] or 'none'}.",
              "", "## Fairness (FCR proxy gap between groups with n>=5, percentage points)", ""]
    lines += [f"- {f}: {d['max_fcr_gap_points']}" for f, d in m["fairness"].items()]
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True, help="JSON file of tickets (list)")
    ap.add_argument("--output", required=True, help="directory for results, decision log and metrics")
    ap.add_argument("--documentation", help="documentation corpus (default from config/pipeline.json)")
    ap.add_argument("--offline", action="store_true", help="do not call the model provider; extractive mode only")
    ap.add_argument("--run-id")
    args = ap.parse_args(argv)

    if args.offline:
        import os
        os.environ["LLM_ENABLED"] = "false"
    in_path = Path(args.input)
    try:
        records, digest = load_records(in_path)
    except Exception as exc:
        print(json.dumps({"error": f"cannot read input: {type(exc).__name__}: {exc}"}), file=sys.stderr)
        return 2
    started = datetime.now(timezone.utc)
    run_id = args.run_id or started.strftime("RUN-%Y%m%dT%H%M%SZ")
    out = Path(args.output) / run_id
    suffix = 1
    while out.exists():  # never mix two runs in one folder
        suffix += 1
        out = Path(args.output) / f"{run_id}-{suffix}"
    run_id = out.name
    out.mkdir(parents=True)
    pipe = SupportPipeline(out, documentation_path=args.documentation, run_id=run_id)

    t0 = time.perf_counter()
    results = []
    with (out / "results.jsonl").open("w", encoding="utf-8") as fh:
        for i, rec in enumerate(records):
            r = pipe.process(rec, i)
            results.append(r)
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            if (i + 1) % 20 == 0 or i + 1 == len(records):
                print(f"[{i + 1}/{len(records)}] processed", file=sys.stderr, flush=True)
    wall = time.perf_counter() - t0
    pipe.log.close()

    logged = sum(1 for line in (out / "decisions.jsonl").read_text(encoding="utf-8").splitlines() if line.strip())
    metrics = compute(results, records, wall)
    metrics["governance"]["decisions_logged"] = logged
    reconciled = logged == len(records) == len(results)
    meta = {"run_id": run_id, "input": str(in_path), "input_sha256": digest, "started_at": started.isoformat(),
            "finished_at": datetime.now(timezone.utc).isoformat(), "reconciled": reconciled,
            "intent_threshold": pipe.classifier.intent_threshold, "retrieval_threshold": pipe.retriever.threshold,
            "prompt_version": pipe.prompt_version, "llm_enabled": pipe.generator.client.enabled,
            "llm_model": pipe.generator.client.model if pipe.generator.client.enabled else None,
            "intent_calibration_dev_oof": pipe.classifier.calibration_table("intent")}
    (out / "metrics.json").write_text(json.dumps({"run": meta, **metrics}, indent=2), encoding="utf-8")
    (out / "metrics_report.md").write_text(render_markdown(metrics, meta), encoding="utf-8")
    print(json.dumps({"run_id": run_id, "output": str(out), "processed": len(results), "logged": logged,
                      "auto": metrics["volume"]["answered_automatically"], "escalated": metrics["volume"]["escalated"],
                      "reconciled": reconciled}))
    return 0 if reconciled else 1


if __name__ == "__main__":
    raise SystemExit(main())

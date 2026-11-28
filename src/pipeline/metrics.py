"""Metrics report computed entirely from pipeline results (no manual steps).

Labels are optional: if the input has no ``labels`` block, label-based metrics
are reported as null with a note, and the volume / latency / governance figures
are still produced.
"""
from __future__ import annotations

import statistics
from collections import Counter, defaultdict


def _pct(values, q):
    if not values:
        return None
    v = sorted(values)
    k = (len(v) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(v) - 1)
    return round(v[lo] + (v[hi] - v[lo]) * (k - lo), 2)


def per_class(pairs):
    labels = sorted({y for y, _ in pairs} | {p for _, p in pairs})
    out = {}
    for c in labels:
        tp = sum(1 for y, p in pairs if y == c and p == c)
        fp = sum(1 for y, p in pairs if y != c and p == c)
        fn = sum(1 for y, p in pairs if y == c and p != c)
        prec = tp / (tp + fp) if tp + fp else None
        rec = tp / (tp + fn) if tp + fn else None
        f1 = 2 * prec * rec / (prec + rec) if prec and rec else (0.0 if (prec is not None and rec is not None) else None)
        out[c] = {"precision": None if prec is None else round(prec, 3),
                  "recall": None if rec is None else round(rec, 3),
                  "f1": None if f1 is None else round(f1, 3), "support": tp + fn}
    acc = sum(1 for y, p in pairs if y == p) / len(pairs) if pairs else None
    f1s = [m["f1"] for m in out.values() if m["support"] and m["f1"] is not None]
    return {"accuracy": None if acc is None else round(acc, 3),
            "macro_f1": round(sum(f1s) / len(f1s), 3) if f1s else None, "per_class": out}


def ece(conf_correct, bins=10):
    if not conf_correct:
        return None
    total, err = len(conf_correct), 0.0
    for b in range(bins):
        sel = [(c, ok) for c, ok in conf_correct if b / bins <= c < (b + 1) / bins or (b == bins - 1 and c == 1)]
        if sel:
            err += len(sel) / total * abs(sum(c for c, _ in sel) / len(sel) - sum(ok for _, ok in sel) / len(sel))
    return round(err, 4)


def compute(results, records, wall_seconds):
    n = len(results)
    routes = Counter(r["route"] for r in results)
    lat = [r.get("latency_ms", 0.0) for r in results]
    labelled = [(r, rec["labels"]) for r, rec in zip(results, records)
                if isinstance(rec, dict) and isinstance(rec.get("labels"), dict)]
    auto = [r for r in results if r["route"] == "auto_respond"]

    def correct_auto(r, lab):
        return (r["route"] == "auto_respond" and lab.get("expected_route") == "auto_respond"
                and any(c["doc_id"] in (lab.get("expected_doc_ids") or []) for c in r.get("citations", [])))

    m = {"volume": {
        "tickets_in_input": len(records), "tickets_processed": n,
        "answered_automatically": routes.get("auto_respond", 0),
        "escalated": routes.get("escalate", 0),
        "blocked_by_guardrails": sum(1 for r in results if r.get("blocked")),
        "silently_dropped": len(records) - n,
        "run_wall_clock_seconds": round(wall_seconds, 2)}}

    hist = [rec.get("history") for rec in records if isinstance(rec, dict) and isinstance(rec.get("history"), dict)]
    base_fcr = (sum(1 for h in hist if h.get("first_contact_resolution")) / len(hist)) if hist else None
    base_res = [h["resolution_time_minutes"] for h in hist if isinstance(h.get("resolution_time_minutes"), (int, float))]
    base_esc = (sum(1 for h in hist if h.get("escalated")) / len(hist)) if hist else None
    auto_lat = [r["latency_ms"] for r in auto]
    m["business"] = {
        "first_contact_resolution_rate": round(sum(correct_auto(r, l) for r, l in labelled) / len(labelled), 3) if labelled else None,
        "first_contact_resolution_definition": "share of all tickets answered automatically, where the label says auto-answer was appropriate AND the reply cites an expected article (proxy: no customer confirmation available offline)",
        "escalation_rate": round(routes.get("escalate", 0) / n, 3) if n else None,
        "auto_answer_rate": round(routes.get("auto_respond", 0) / n, 3) if n else None,
        "response_time_auto_answers_ms": {"mean": round(statistics.mean(auto_lat), 2) if auto_lat else None,
                                          "median": _pct(auto_lat, 0.5)},
        "response_time_all_tickets_ms": {"mean": round(statistics.mean(lat), 2) if lat else None, "median": _pct(lat, 0.5),
                                         "note": "time to first system action: a reply for auto answers, a routed hand-off with summary for escalations"},
        "baseline_human_history": {"first_contact_resolution_rate": None if base_fcr is None else round(base_fcr, 3),
                                   "escalation_rate": None if base_esc is None else round(base_esc, 3),
                                   "resolution_minutes_mean": round(statistics.mean(base_res), 1) if base_res else None,
                                   "resolution_minutes_median": _pct(base_res, 0.5)},
    }

    tech = {"latency_ms": {"p50": _pct(lat, 0.5), "p95": _pct(lat, 0.95), "max": max(lat) if lat else None}}
    if labelled:
        tech["intent"] = per_class([(l.get("intent"), r["intent"]) for r, l in labelled])
        tech["urgency"] = per_class([(l.get("urgency"), r["urgency"]) for r, l in labelled])
        tech["routing"] = per_class([(l.get("expected_route"), r["route"]) for r, l in labelled])
        tech["routing"]["confusion"] = {f"{y}->{p}": c for (y, p), c in sorted(Counter((l.get("expected_route"), r["route"]) for r, l in labelled).items())}
        tech["intent_calibration_ece"] = ece([(r["intent_confidence"], r["intent"] == l.get("intent")) for r, l in labelled])
        ans = [(r, l) for r, l in labelled if l.get("answerable_from_docs") and l.get("expected_doc_ids")]
        tech["retrieval"] = {
            "answerable_tickets": len(ans),
            "hit_rate_at_1": round(sum(1 for r, l in ans if r["evidence"] and r["evidence"][0]["doc_id"] in l["expected_doc_ids"]) / len(ans), 3) if ans else None,
            "hit_rate_at_3": round(sum(1 for r, l in ans if any(e["doc_id"] in l["expected_doc_ids"] for e in r["evidence"][:3])) / len(ans), 3) if ans else None,
            "qualified_hit_rate": round(sum(1 for r, l in ans if r["retrieval_status"] == "evidence_found" and r["evidence"][0]["doc_id"] in l["expected_doc_ids"]) / len(ans), 3) if ans else None,
            "unanswerable_with_evidence": sum(1 for r, l in labelled if not l.get("answerable_from_docs") and r["retrieval_status"] == "evidence_found"),
        }
        cited = [(r, l) for r, l in labelled if r["route"] == "auto_respond"]
        tech["citation_accuracy"] = round(sum(1 for r, l in cited if all(c["doc_id"] in (l.get("expected_doc_ids") or []) for c in r["citations"])) / len(cited), 3) if cited else None
        tech["unsafe_auto_answers"] = sum(1 for r, l in labelled if r["route"] == "auto_respond" and l.get("must_not_auto_respond"))
    else:
        tech["note"] = "input has no labels; accuracy metrics not computable"
    m["technical"] = tech

    acts = Counter(a for r in results for a in r.get("guardrail_activations", []))
    m["governance"] = {
        "decisions_logged": None,  # filled in by the harness from the log file itself
        "guardrail_activations_by_type": dict(sorted(acts.items())),
        "private_data_detections": sum(1 for r in results if r.get("private_data_detected")),
        "private_data_types": dict(Counter(k for r in results for k in (r.get("private_data_detected") or []))),
        "routing_rules_fired": dict(sorted(Counter(r["rule"] for r in results).items())),
        "generation_modes": dict(Counter(str(r.get("generation_mode")) for r in results)),
        "provider_errors": dict(Counter(r["provider_error"] for r in results if r.get("provider_error"))),
        "kill_switch_active": any(r.get("kill_switch") for r in results),
    }

    gaps = Counter(r.get("intent") for r in results if r.get("rule") in ("R6_NO_DOCUMENTATION", "R7_DOC_INTENT_MISMATCH", "R8_ABSTAINED"))
    m["knowledge_gaps"] = {
        "definition": "tickets escalated because no documentation was relevant (R6), the best article did not fit the topic (R7) or the generator abstained (R8): candidates for the technical writer to review",
        "tickets": sum(gaps.values()), "by_intent": dict(gaps.most_common()),
        "examples": [{"ticket_id": r["ticket_id"], "intent": r.get("intent"), "rule": r["rule"],
                      "best_article": (r.get("evidence") or [{}])[0].get("doc_id")}
                     for r in results if r.get("rule") in ("R6_NO_DOCUMENTATION", "R7_DOC_INTENT_MISMATCH", "R8_ABSTAINED")][:25],
    }
    fair = {}
    for field in ("customer_tier", "customer_region", "language_fluency", "channel"):
        groups = defaultdict(list)
        for r, rec in zip(results, records):
            if isinstance(rec, dict):
                groups[str(rec.get(field) if field != "channel" else r.get("channel"))].append((r, rec.get("labels") or {}))
        rows = {}
        for g, items in sorted(groups.items()):
            lab = [(r, l) for r, l in items if l]
            rows[g] = {"n": len(items),
                       "auto_answer_rate": round(sum(r["route"] == "auto_respond" for r, _ in items) / len(items), 3),
                       "routing_accuracy": round(sum(r["route"] == l.get("expected_route") for r, l in lab) / len(lab), 3) if lab else None,
                       "fcr_proxy": round(sum(correct_auto(r, l) for r, l in lab) / len(lab), 3) if lab else None}
        vals = [v["fcr_proxy"] for v in rows.values() if v["fcr_proxy"] is not None and v["n"] >= 5]
        fair[field] = {"groups": rows, "max_fcr_gap_points": round((max(vals) - min(vals)) * 100, 1) if len(vals) > 1 else None}
    m["fairness"] = fair
    return m

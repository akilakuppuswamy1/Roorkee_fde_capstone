"""The SupportPipeline: one call per ticket, always returns a result, always logs."""
from __future__ import annotations

import hashlib
import json
import os
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

from .classify import TicketClassifier
from .decision_log import DecisionLog
from .generate import PROMPT_PATH, Generator, render_reply
from .guardrails import check_input, check_output, find_private_data, redact
from .ingest import normalise
from .retrieve import DocumentRetriever, RetrievalOutcome, intent_doc_map
from .route import RouteDecision, post_generation_route, pre_generation_route

ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "config" / "pipeline.json"


def _resolve(p: str | Path) -> Path:
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


def kill_switch_active() -> bool:
    return (os.environ.get("AUTO_RESPOND_ENABLED", "true").lower() == "false"
            or (ROOT / "KILL_SWITCH").exists())


def prompt_version() -> str:
    try:
        head = PROMPT_PATH.read_text(encoding="utf-8").splitlines()[:2]
        return head[0].split(":", 1)[1].strip() + " v" + head[1].split(":", 1)[1].strip()
    except Exception:
        return "unknown"


class SupportPipeline:
    def __init__(self, log_dir: Path, config_path: Path = CONFIG_PATH, documentation_path=None,
                 generator: Generator | None = None, run_id: str | None = None):
        self.config = json.loads(Path(config_path).read_text(encoding="utf-8"))
        doc_path = _resolve(documentation_path or self.config["documentation_path"])
        train_path = _resolve(self.config["training_path"])
        self.retriever = DocumentRetriever(doc_path, float(self.config["retrieval_min_score"]),
                                           int(self.config["retrieval_max_passages"]))
        self.classifier = TicketClassifier(train_path)
        self.intent_docs = intent_doc_map(train_path, float(self.config["intent_doc_min_share"]))
        self.generator = generator or Generator()
        self.log = DecisionLog(log_dir)
        self.run_id = run_id or datetime.now(timezone.utc).strftime("RUN-%Y%m%dT%H%M%SZ")
        self.prompt_version = prompt_version()

    def process(self, record, position: int = 0) -> dict:
        start = time.perf_counter()
        try:
            result = self._process(record, position)
        except Exception as exc:  # last line of defence: never drop a ticket
            tid = record.get("ticket_id") if isinstance(record, dict) else None
            result = {"ticket_id": str(tid or f"UNKNOWN-{position:05d}"), "channel": None,
                      "route": "escalate", "rule": "R99_INTERNAL_ERROR",
                      "reason": f"internal error ({type(exc).__name__}); sent to a person",
                      "blocked": False, "guardrail_checks": [], "guardrail_activations": []}
        result["latency_ms"] = round((time.perf_counter() - start) * 1000, 2)
        result["decision_id"] = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{self.run_id}/{position}/{result['ticket_id']}"))
        result["run_id"] = self.run_id
        result["timestamp"] = datetime.now(timezone.utc).isoformat()
        result["kill_switch"] = kill_switch_active()
        result["prompt_version"] = self.prompt_version
        self.log.write(result)
        return result

    def _process(self, record, position):
        t = normalise(record, position)
        text = t.text
        cls = self.classifier.classify(text)
        in_guard = check_input(text)
        pii_in = find_private_data(text)
        retrieval = self.retriever.search(text) if text else RetrievalOutcome("no_relevant_documentation", reason="empty ticket")
        base = {
            "ticket_id": t.ticket_id, "channel": t.channel, "original_channel": t.original_channel,
            "input_issues": t.input_issues, "customer": t.customer,
            "intent": cls.intent, "intent_confidence": cls.intent_confidence,
            "urgency": cls.urgency, "urgency_confidence": cls.urgency_confidence,
            "alternatives": cls.alternatives, "intent_threshold": self.classifier.intent_threshold,
            "retrieval_status": retrieval.status, "retrieval_threshold": self.retriever.threshold,
            "evidence": retrieval.top_candidates,
            "private_data_detected": pii_in,
            "text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            "redacted_excerpt": redact(text)[:200],
        }
        checks = list(in_guard.checks)
        decision: RouteDecision | None = pre_generation_route(
            t, cls, retrieval, self.intent_docs, self.classifier.intent_threshold, in_guard,
            auto_respond_enabled=not kill_switch_active())
        draft = None
        reply = None
        if decision is None:
            allowed = self.intent_docs.get(cls.intent)
            passages = [p for p in retrieval.passages if not allowed or p.source_document_id in allowed]
            retrieval.passages = passages
            draft = self.generator.draft(t, passages)
            if draft.status == "answer":
                reply = render_reply(draft.body)
                out_guard = check_output(reply, draft.model_json, tuple(retrieval.passages))
                checks += out_guard.checks
            else:
                out_guard = None
            decision = post_generation_route(draft, out_guard) if out_guard else post_generation_route(draft, check_output("", draft.model_json, ()))
        sent = decision.route == "auto_respond"
        blocked = decision.rule in ("R2_INPUT_GUARDRAIL", "R9_OUTPUT_BLOCKED")
        base.update({
            "route": decision.route, "rule": decision.rule, "reason": decision.reason,
            "response": reply if sent else None,
            "citations": [{"evidence_id": c, "doc_id": c.split(":chunk:")[0]} for c in (draft.citations if draft and sent else [])],
            "generation_mode": draft.mode if draft else None,
            "model": draft.model if draft else None,
            "provider_error": draft.provider_error if draft else None,
            "generation_notes": draft.notes if draft else [],
            "guardrail_checks": [c.as_dict() for c in checks],
            "guardrail_activations": [c.name for c in checks if not c.passed],
            "blocked": blocked,
        })
        if not sent:
            base["escalation_package"] = {
                "summary": f"{cls.intent.replace('_', ' ')} ticket via {t.channel}, urgency {cls.urgency}. {decision.reason}.",
                "suggested_queue": "security" if cls.intent == "security_incident" else ("tier2" if cls.urgency == "high" else "tier1"),
                "draft_reply_for_agent": (("[AI-generated draft - review before sending]\n" + reply)
                                          if (draft and draft.status == "answer" and not blocked) else None),
                "retrieved_sources": retrieval.top_candidates[:3],
            }
        return base

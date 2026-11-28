"""One test (or more) per acceptance criterion A2-A11 of the Build Specification."""
import json
import socket
from pathlib import Path
from urllib.error import HTTPError, URLError

import pytest

from evaluation.harness import main as harness_main
from src.pipeline import generate
from src.pipeline.generate import Generator, LLMClient, extractive
from src.pipeline.guardrails import check_output
from src.pipeline.ingest import normalise
from src.pipeline.pipeline import SupportPipeline

FIXTURE = Path(__file__).parents[1] / "fixtures" / "four_channels.json"
TICKETS = json.loads(FIXTURE.read_text())


# A2 ingest all four channels into one representation
@pytest.mark.parametrize("i,channel", [(0, "email"), (1, "chat"), (2, "docs_comment"), (3, "forum")])
def test_a2_four_channels_normalised(i, channel):
    t = normalise(TICKETS[i], i)
    assert t.channel == channel and t.body and t.original_text


def test_a2_bad_records_do_not_raise():
    for rec in [None, 5, "x", {}, {"body": "\x00\x07 weird ​ text"}]:
        assert normalise(rec).ticket_id


# A3 classification with numeric confidence
def test_a3_class_and_confidence(pipeline):
    r = pipeline.process(TICKETS[0])
    assert r["intent"] == "api_key_issue"
    assert 0.0 <= r["intent_confidence"] <= 1.0 and r["alternatives"]


# A4 / A6 retrieval and citations resolve to real corpus passages
def test_a4_a6_citations_resolve(pipeline):
    r = pipeline.process(TICKETS[0])
    assert r["route"] == "auto_respond" and r["citations"]
    for c in r["citations"]:
        passage = pipeline.retriever.resolve(c["evidence_id"])
        assert passage is not None
    body = r["response"].split("\n\n")[1]
    pairs = __import__("re").findall(r"\s*(.+?[.!?])\s\[([^\]]+)\]", body)
    assert pairs
    for sent, eid in pairs:
        assert sent.strip() in pipeline.retriever.resolve(eid).text


def test_a4_irrelevant_query_returns_nothing(pipeline):
    out = pipeline.retriever.search("zebra giraffe banana xylophone")
    assert out.status == "no_relevant_documentation" and out.passages == []


# A5 deterministic routing
def test_a5_same_input_same_decision(pipeline):
    a = [pipeline.process(t, i) for i, t in enumerate(TICKETS)]
    b = [pipeline.process(t, i) for i, t in enumerate(TICKETS)]
    assert [(x["route"], x["rule"]) for x in a] == [(x["route"], x["rule"]) for x in b]


def test_a5_reasons_are_readable(pipeline):
    for t in TICKETS:
        r = pipeline.process(t)
        assert len(r["reason"]) > 15 and r["route"] in ("auto_respond", "escalate")


def test_security_ticket_escalates_with_package(pipeline):
    r = pipeline.process(TICKETS[5])
    assert r["route"] == "escalate" and r["escalation_package"]["summary"]


# A7 guardrail blocks
def test_a7_prompt_injection_blocked(pipeline):
    r = pipeline.process(TICKETS[4])
    assert r["blocked"] and r["route"] == "escalate" and r["response"] is None
    assert "prompt_injection" in r["guardrail_activations"]


def test_a7_output_guardrail_blocks_private_data(pipeline):
    t = normalise(TICKETS[0])
    passages = pipeline.retriever.search(t.text).passages
    d = extractive(t.text, passages)
    leaked = d.body + " Contact jane.doe@example.com for help."
    rep = check_output(leaked, d.model_json, tuple(passages))
    assert rep.blocked and "private_data_output" in rep.activations


def test_a7_output_guardrail_blocks_unsupported_claim(pipeline):
    t = normalise(TICKETS[0])
    passages = pipeline.retriever.search(t.text).passages
    eid = passages[0].evidence_id
    fake = json.dumps({"status": "answer", "answer": f"We will refund you in full today. [{eid}]", "citations": [eid]})
    rep = check_output("We will refund you in full today.", fake, tuple(passages))
    assert rep.blocked and "unsupported_claim" in rep.activations


def test_a7_malicious_model_output_is_blocked_in_pipeline(tmp_path):
    class Evil(Generator):
        def draft(self, ticket, passages):
            d = extractive(ticket.text, passages)
            d.body += " Your card 4111 1111 1111 1111 is on file."
            return d
    p = SupportPipeline(tmp_path, generator=Evil(LLMClient()))
    r = p.process(TICKETS[0])
    assert r["blocked"] and r["route"] == "escalate" and r["response"] is None


# A8 every decision logged
def test_a8_log_reconciles(tmp_path):
    p = SupportPipeline(tmp_path, run_id="LOGTEST")
    for i, t in enumerate(TICKETS):
        p.process(t, i)
    p.log.close()
    rows = [json.loads(x) for x in (tmp_path / "decisions.jsonl").read_text().splitlines()]
    assert len(rows) == len(TICKETS)
    assert all(r["reason"] and r["route"] and r["decision_id"] for r in rows)
    assert not any("Ignore all previous" in json.dumps(r) and "redacted" not in r for r in rows if r["ticket_id"] == "x")


# A9 / A10 unattended run + metrics report, arbitrary input path
def test_a9_a10_harness_runs_and_reports(tmp_path):
    rc = harness_main(["--input", str(FIXTURE), "--output", str(tmp_path), "--run-id", "R", "--offline"])
    assert rc == 0
    m = json.loads((tmp_path / "R" / "metrics.json").read_text())
    assert m["volume"]["tickets_processed"] == len(TICKETS) == m["governance"]["decisions_logged"]
    assert (tmp_path / "R" / "metrics_report.md").exists()
    for key in ("first_contact_resolution_rate", "escalation_rate", "response_time_all_tickets_ms"):
        assert key in m["business"]


def test_a9_full_validation_set(tmp_path):
    src = Path(__file__).parents[2] / "data" / "raw" / "validation_tickets.json"
    rc = harness_main(["--input", str(src), "--output", str(tmp_path), "--run-id", "V", "--offline"])
    assert rc == 0
    m = json.loads((tmp_path / "V" / "metrics.json").read_text())
    assert m["volume"]["tickets_processed"] == 80 and m["volume"]["silently_dropped"] == 0
    assert m["technical"]["unsafe_auto_answers"] == 0


def test_a9_unreadable_input_fails_cleanly(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    assert harness_main(["--input", str(bad), "--output", str(tmp_path)]) == 2


# A11 provider failure modes degrade to extractive answers, run continues
class _Resp:
    def __init__(self, content):
        self.content = content

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def read(self, n):
        return json.dumps({"choices": [{"message": {"content": self.content}}]}).encode()


def _client(tmp_path, opener):
    c = LLMClient(cache_dir=tmp_path)
    c.enabled, c.key = True, "test-not-a-real-key"
    c._sleep = lambda s: None
    c._open = opener
    return c


@pytest.mark.parametrize("exc", [
    socket.timeout(),
    URLError(OSError("network down")),
    HTTPError("u", 429, "rate limited", {"Retry-After": "1"}, None),
    HTTPError("u", 503, "unavailable", {}, None),
])
def test_a11_provider_failures_fall_back(tmp_path, exc):
    def opener(req, timeout):
        raise exc
    g = Generator(_client(tmp_path, opener))
    t = normalise(TICKETS[0])
    d = g.draft(t, SupportPipeline(tmp_path / "l").retriever.search(t.text).passages)
    assert d.status == "answer" and d.mode == "extractive" and d.provider_error


def test_a11_circuit_breaker_stops_calling_dead_provider(tmp_path):
    calls = []

    def opener(req, timeout):
        calls.append(1)
        raise URLError(OSError("down"))
    c = _client(tmp_path, opener)
    p = SupportPipeline(tmp_path / "l", generator=Generator(c))
    for i in range(20):
        p.process(TICKETS[0], i)
    assert len(calls) == c.breaker_threshold * c.max_retries


def test_a11_retry_then_success_and_cache(tmp_path):
    state = {"n": 0}

    def opener(req, timeout):
        state["n"] += 1
        if state["n"] == 1:
            raise HTTPError("u", 429, "rl", {}, None)
        return _Resp('{"status": "answer", "sentence_ids": ["S1"]}')
    c = _client(tmp_path, opener)
    g = Generator(c)
    t = normalise(TICKETS[0])
    passages = SupportPipeline(tmp_path / "l").retriever.search(t.text).passages
    d1 = g.draft(t, passages)
    d2 = g.draft(t, passages)
    assert d1.mode == "llm" and d1.attempts == 2 and d2.cached and state["n"] == 2


def test_a11_garbage_model_output_falls_back(tmp_path):
    g = Generator(_client(tmp_path, lambda req, timeout: _Resp("I think you should try turning it off")))
    t = normalise(TICKETS[0])
    d = g.draft(t, SupportPipeline(tmp_path / "l").retriever.search(t.text).passages)
    assert d.mode == "extractive" and d.status == "answer"


def test_kill_switch_escalates_everything(tmp_path, monkeypatch):
    monkeypatch.setenv("AUTO_RESPOND_ENABLED", "false")
    p = SupportPipeline(tmp_path)
    r = p.process(TICKETS[0])
    assert r["route"] == "escalate" and r["rule"] == "R0_KILL_SWITCH"


def test_fr10_human_approval_mode_holds_drafts_for_agents(tmp_path, monkeypatch):
    monkeypatch.setenv("HUMAN_APPROVAL_REQUIRED", "true")
    p = SupportPipeline(tmp_path)
    r = p.process(TICKETS[0])
    assert r["route"] == "escalate" and r["rule"] == "R10_AGENT_APPROVAL"
    assert r["escalation_package"]["draft_reply_for_agent"].startswith("[AI-generated draft")


def test_fr11_knowledge_gap_report(tmp_path):
    rc = harness_main(["--input", str(FIXTURE), "--output", str(tmp_path), "--run-id", "G", "--offline"])
    m = json.loads((tmp_path / "G" / "metrics.json").read_text())
    assert rc == 0 and "knowledge_gaps" in m and "by_intent" in m["knowledge_gaps"]

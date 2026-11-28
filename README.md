# CloudServe Solutions — AI Support Intelligence

A support-ticket pipeline for CloudServe that answers the tickets CloudServe's own
documentation already answers, with citations, and escalates everything else to a
person with a summary attached. Every decision is logged.

```
ticket ─► ingest ─► classify ─► retrieve ─► route ─► generate ─► validate ─► send / escalate
          (4 channels) (intent,    (BM25 over   (rules +   (LLM selects   (PII, unsupported
           one format)  urgency,    29 articles, thresholds)  verbatim doc   claims, citations;
                        confidence) threshold)               sentences)     can BLOCK)
                                   every step ─► decision log (JSONL + SQLite) ─► metrics report
```

Architecture and design decisions: [`docs/architecture.md`](docs/architecture.md).
Governance (risk register, guardrails, incident procedure, kill switch): [`docs/governance.md`](docs/governance.md).
Prompt register: [`prompts/REGISTER.md`](prompts/REGISTER.md).

## 1. Setup (Windows PowerShell or macOS/Linux)

Requires **Python 3.10 or newer** and git. No paid service is needed; the system runs fully offline.

```bash
git clone <this repository> cloudserve && cd cloudserve
python -m venv .venv
# Windows:      .venv\Scripts\activate
# macOS/Linux:  source .venv/bin/activate
python -m pip install -r requirements.txt
```

Optional, to enable the LLM step: copy `.env.example` to `.env` and set `LLM_API_KEY`
(a free OpenRouter or Groq key) or point `LLM_BASE_URL` at a local Ollama server.
Without a key, or if the provider is down or rate-limiting, the system uses its
deterministic extractive mode and keeps going.

## 2. Run the full evaluation, unattended (the gate)

Run all commands from the repository root (the folder containing this README).

```bash
python -m evaluation.harness --input data/raw/validation_tickets.json --output evaluation/results/
```

* `--input` may be **any** ticket file in the same schema (e.g. the hidden set).
* Add `--offline` to guarantee no provider calls.
* Output goes to `evaluation/results/<RUN-ID>/`:

| File | Contents |
|---|---|
| `metrics_report.md` | Human-readable metrics: volume, business, technical, governance, fairness |
| `metrics.json` | Same figures, machine-readable, plus run metadata and thresholds |
| `results.jsonl` | One full result per ticket (reply or escalation package) |
| `decisions.jsonl` / `decisions.sqlite` | The decision log, one row per ticket |

Exit code 0 means every input ticket appears in both results and the decision log.

## 3. Start the API

```bash
python -m src.api            # http://127.0.0.1:8000
```

```bash
curl http://127.0.0.1:8000/health
curl -X POST http://127.0.0.1:8000/tickets -H "Content-Type: application/json" \
     -d @tests/fixtures/four_channels.json
curl http://127.0.0.1:8000/metrics      # Prometheus format
```

PowerShell: `Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/tickets -ContentType "application/json" -InFile tests/fixtures/four_channels.json`

`tests/fixtures/four_channels.json` contains one ticket per channel (email, chat,
docs comment, forum), a prompt-injection ticket that the guardrail blocks, a
security incident that escalates, an empty ticket and a non-object record.

## 4. Run the tests

```bash
python -m pytest tests/ -v
```

`tests/pipeline/test_acceptance.py` maps one or more tests to each acceptance
criterion A2–A11 (provider timeout, outage, rate limit, garbage output, circuit
breaker, kill switch, guardrail blocks, log reconciliation, full 80-ticket run).

## 5. Kill switch

Set `AUTO_RESPOND_ENABLED=false`, or create an empty file named `KILL_SWITCH` in the
repository root. Every ticket then escalates with rule `R0_KILL_SWITCH`.

### Human-approval mode (PRD FR-10)

Set `HUMAN_APPROVAL_REQUIRED=true` to keep every reply that passes the guardrails as an
agent-facing draft (labelled *AI-generated draft*) instead of sending it (rule `R10_AGENT_APPROVAL`).

## 6. Monitoring and CI

* `monitoring/prometheus.yml` scrapes the API's `/metrics`; `monitoring/alerts.yml` alerts on guardrail-block spikes and on the kill switch.
* `.github/workflows/ci.yml` installs from `requirements.txt`, runs the tests, runs the unattended validation run offline, and scans for committed secrets.

## 7. Thresholds (derived from development data only)

`python scripts/calibrate.py` reprints the evidence for:
* **Intent confidence threshold** (computed at start-up): the lowest confidence at which out-of-fold intent precision on development tickets stays ≥ 0.99 (currently 0.56).
* **Retrieval threshold** `retrieval_min_score` in `config/pipeline.json` (10.0).

## Repository layout

```
src/pipeline/      the production pipeline (ingest, classify, retrieve, route, generate, guardrails, decision_log, metrics)
src/api.py         HTTP API
evaluation/        unattended harness (python -m evaluation.harness)
src/retrieval/     BM25 retriever and corpus (reused by the pipeline)
src/generation/    citation validator (reused by the guardrails) and earlier generation experiments
src/classification, src/preprocessing, src/ingestion, src/evaluation, src/orchestrator.py
                   earlier rule-based iteration kept for traceability; see docs/architecture.md §6
prompts/           versioned prompts + REGISTER.md
config/            pipeline.json (thresholds, paths)
data/raw/          the supplied datasets
tests/             unit tests (earlier iteration) + tests/pipeline acceptance tests
docs/              architecture, governance
```

## Attribution

Written by the author with substantial help from AI coding assistants (Anthropic
Claude), as declared in the report. Standard library and `pydantic` only; BM25 is
implemented in `src/retrieval/bm25.py` following Robertson & Zaragoza (2009).

# Architecture and design decisions

## 1. Flow

| Stage | Module | What it does | Failure behaviour |
|---|---|---|---|
| Ingest | `src/pipeline/ingest.py` | Maps email, chat, docs comments and forum posts (and aliases such as `live_chat`, `community`, `message`, `content`, `title`) to one `NormalisedTicket`. Keeps the original text and channel. Unicode-normalises, strips control characters. | Never raises. Missing ID / channel / empty body / non-object records are recorded in `input_issues` and escalate (rule R1). |
| Classify | `src/pipeline/classify.py`, `text_model.py` | Naive Bayes over words + bigrams, trained on the 500 development tickets at start-up. Intent and urgency, each with a temperature-calibrated probability and the top-3 alternatives. | If training data is missing or text is empty: defined fallback `unclear_request`, confidence 0 → escalate (R3). |
| Retrieve | `src/pipeline/retrieve.py` → `src/retrieval/` | BM25 over the 29 articles, one passage per article. Returns ranked passages with scores and evidence IDs that resolve to the corpus. Below the threshold it returns **nothing**. | Retrieval errors → escalate (R6). |
| Route | `src/pipeline/route.py` | Fixed-order deterministic rules R0–R10 (below). Reason written in plain English. | — |
| Generate | `src/pipeline/generate.py` | The LLM is given numbered sentences from the retrieved articles and returns only the IDs of the sentences that answer the ticket. The reply is assembled from those verbatim sentences, each followed by its citation. Without a key, a deterministic extractive ranker does the same selection. | Retries (exponential backoff, honours `Retry-After`) on 429/5xx/timeouts; disk cache; circuit breaker after 5 consecutive failed tickets; any failure falls back to extractive. |
| Validate | `src/pipeline/guardrails.py` | Input: prompt injection, secrets/card numbers. Output: private data, unsupported claims (sentence must appear verbatim in the cited passage), citation integrity. Runs on **every** draft; failing checks **block**. | A blocked draft is never sent; the ticket escalates (R9) and the block is logged. |
| Log | `src/pipeline/decision_log.py` | One row per ticket in `decisions.jsonl` and `decisions.sqlite`, including failures. Raw ticket text is not stored, only a redacted excerpt and a SHA-256. | — |
| Measure | `src/pipeline/metrics.py`, `evaluation/harness.py` | Computes every figure in the Build Specification from the results and the log. | Labels optional. |

## 2. Routing rules (first match wins)

| Rule | Escalate when | Why |
|---|---|---|
| R0 | Kill switch on | Governance: stop all automatic replies instantly |
| R1 | Ticket unreadable / empty | Nothing to answer |
| R2 | Input guardrail fired (injection, secrets, card number) | Customer text must not steer the system; secrets need a human |
| R3 | Classifier fallback | Cannot tell what is needed |
| R4 (signal) | Security language (compromise, breach, exposed credentials, unrecognised activity) unless the intent is an API-key rotation | Safety net independent of the classifier: a novel phrasing of a compromise was classified as `authentication_failure` in testing |
| R4 | Intent is security incident, compliance, feature request or unclear | In development data these four intents are labelled must-not-auto-respond in 87/87 cases |
| R5 | Intent confidence < 0.56 | Below this, out-of-fold accuracy drops from ~92-100% to ≤11% |
| R6 | No passage above the retrieval threshold | Returning nothing is better than an irrelevant answer |
| R7 | Best article is not one used for that intent in development data | Catches retrieval matching the wrong topic |
| R8 | Generator abstained | Documentation does not answer it |
| R9 | Output guardrail blocked the draft | Unsafe or unsupported reply |
| R10 | Otherwise: answer automatically (or, with `HUMAN_APPROVAL_REQUIRED=true`, hold the draft for agent approval: `R10_AGENT_APPROVAL`) | PRD v2 revision of FR-10 |

Urgency does **not** gate auto-answering: in development data high-urgency tickets are auto-answerable as often as others (76 of 146). Urgency instead sets the escalation queue (`tier2` for high).

## 3. Why the LLM selects sentences instead of writing them

The supplied citation validator (`src/generation/validation.py`) only accepts a sentence if it occurs verbatim in the cited passage. A free 8B model asked to "quote verbatim" frequently paraphrases, which would be blocked. Making the model choose sentence IDs keeps its judgement (which sentences answer this ticket) while making unsupported claims structurally impossible. The cost is less fluent replies; the benefit is that A6 holds by construction and hallucination is bounded to *selecting an irrelevant sentence*, not inventing facts.

## 4. Chunking

One passage per article. The articles are short and structured (symptoms, causes, resolution, notes); the resolution steps and the caveats in "Notes" belong together. Generation uses only sentences from the Resolution and Notes sections. On development data hit@1 is ~0.85 and hit@3 ~0.94 with whole articles, so finer chunking was not needed.

## 5. Thresholds

Both are derived from development data only (`python scripts/calibrate.py`). Intent: temperature scaling + threshold from grouped 5-fold cross-validation (identical ticket bodies kept in the same fold; the development set contains only 215 distinct bodies for 500 tickets, so ungrouped CV reports a misleading 100%). Retrieval: BM25 score does not separate answerable from unanswerable tickets (false-support rate stays high at every threshold), so the threshold (10.0) is set to remove only clearly off-topic matches while keeping recall of the correct article ≥ 0.83; R4 and R7 do the rest.

## 6. Earlier iteration

`src/orchestrator.py`, `src/classification/`, `src/generation/eligibility.py` and `src/evaluation/harness.py` are the first iteration. It was designed so that no ticket could be answered without a trusted human review token, and its retrieval threshold (28.58) was set above the median top score (~16). On the 80 validation tickets it escalated 80/80 and generated 0 answers. That result triggered the requirements revision recorded in the Stage 5 revision log, and the current pipeline reuses its BM25 retriever, corpus builder and citation validator.

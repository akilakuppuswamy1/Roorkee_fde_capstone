# Governance

## 1. Decision log

Every ticket produces exactly one row in `decisions.jsonl` and `decisions.sqlite`
(`src/pipeline/decision_log.py`), including malformed tickets and internal errors.
The harness counts the rows and fails (exit 1) if they do not reconcile with the input.

Fields: `decision_id, run_id, timestamp, ticket_id, channel, route, rule, reason, intent,
intent_confidence, urgency, urgency_confidence, alternatives, intent_threshold,
retrieval_status, retrieval_threshold, evidence, citations, generation_mode, model,
prompt_version, provider_error, guardrail_checks, guardrail_activations, blocked,
private_data_detected, kill_switch, latency_ms, text_sha256, redacted_excerpt, escalation_package`.

Raw ticket text is not logged: only a SHA-256 and a 200-character redacted excerpt
(emails, phone numbers, card numbers and secrets replaced).

## 2. Guardrails

| Guardrail | Where | Blocks? | Test |
|---|---|---|---|
| Prompt injection (instruction-like text, refund demands) | input | yes → escalate | `test_a7_prompt_injection_blocked` |
| Secrets / payment card in ticket | input | yes → escalate | pipeline check in `tests/pipeline` |
| Private data in reply (email, phone, card, key) | output | yes | `test_a7_output_guardrail_blocks_private_data`, `test_a7_malicious_model_output_is_blocked_in_pipeline` |
| Unsupported claim (sentence not verbatim in cited passage) | output | yes | `test_a7_output_guardrail_blocks_unsupported_claim` |
| Citation integrity (IDs must be the retrieved passages) | output | yes | validator unit tests |
| Injection separation | prompt | — | ticket inside `<ticket>` tags, declared untrusted; model can only return sentence IDs |

Guardrails cannot be disabled by a flag. The only switch is the kill switch, which makes the system *more* conservative.

## 3. Risk register (draft — owner to review)

| # | Risk | Likelihood | Impact | Mitigation in the system | Residual |
|---|---|---|---|---|---|
| 1 | Wrong answer sent to a customer | Medium | Medium | Replies contain only verbatim documentation sentences; intent threshold from data; R7 topic check; reply invites a human follow-up | Correct sentences can still be irrelevant to the exact problem (citation accuracy on validation ≈ 0.66 against labels) |
| 2 | Security incident answered automatically | Low | High | R4 always escalates `security_incident`; secrets in a ticket escalate (R2) | Depends on intent classification; 0 must-not-auto-respond tickets were auto-answered on validation |
| 3 | Prompt injection redirects the system | Medium | High | Input guardrail; ticket text is data in tags; model only returns IDs; output validator | Novel phrasing could pass the regex, but the model still cannot write free text |
| 4 | Private data leaked in a reply | Low | High | Output PII check blocks; replies are assembled from docs only | — |
| 5 | Provider outage or rate limiting stalls the run | High (free tier) | Medium | Retries + backoff, cache, circuit breaker, extractive fallback | Reply quality falls back to keyword ranking |
| 6 | Unequal quality across customer groups | Medium | Medium | Fairness section of every metrics report (tier, region, language fluency, channel) | Non-fluent writing may match docs less well; monitor the gap |
| 7 | Over-escalation hides the benefit | Medium | Medium | Escalation and FCR reported every run against the human baseline | — |
| 8 | Stale documentation produces outdated answers | Medium | Medium | `last_reviewed_days_ago` is available in the corpus; flagged for the technical writer | Not yet enforced in routing |
| 9 | Credentials committed | Low | High | `.env` git-ignored; CI secret scan | — |

## 4. Fairness audit

Every run's `metrics_report.md` / `metrics.json` (`fairness`) reports, per customer tier,
region, language fluency and channel: group size, auto-answer rate, routing accuracy
and the FCR proxy, plus the largest FCR gap (percentage points) between groups of ≥ 5
tickets. Target: gap < 5 points. Small groups (n < 20) are too small for firm conclusions.

## 5. Incident procedure

1. **Detect**: alert from `monitoring/alerts.yml` (block spike), a customer complaint, or a reviewer spotting a bad reply.
2. **Contain (minutes)**: switch on the kill switch (`AUTO_RESPOND_ENABLED=false` or `touch KILL_SWITCH`). All new tickets escalate; `/health` and `/metrics` show `kill_switch = 1`.
3. **Assess**: find affected decisions in `decisions.sqlite` (`SELECT * FROM decisions WHERE rule='R10_AUTO_ANSWER' AND timestamp > ...`). The log holds the rule, evidence, citations, model and prompt version of each.
4. **Notify**: Head of Support; customers who received a wrong reply get a human follow-up.
5. **Fix and verify**: change the rule, threshold, prompt or document; re-run `python -m evaluation.harness` on development and validation data; compare with the previous metrics report.
6. **Restore**: remove the kill switch; record the incident, cause and change in the revision log.

## 6. Kill switch

`AUTO_RESPOND_ENABLED=false` or a `KILL_SWITCH` file in the repository root. Checked on
every ticket (no restart needed for the file). Tested by `test_kill_switch_escalates_everything`.

# Prompt register

| ID | Version | File | Purpose | Status | Requirement | Change from previous |
|---|---|---|---|---|---|---|
| GEN-01 | 1.0 | `prompts/generation/answer_v1.txt` | Ask the model to write a grounded answer using verbatim sentences with `[EVIDENCE_ID]` markers | Retired | Grounded, cited answers | — |
| GEN-02 | 2.0 | `prompts/generation/select_sentences_v2.txt` | Model selects IDs of numbered documentation sentences; code assembles the reply | **Active** | Grounded, cited answers; injection separation | Model no longer writes text: GEN-01 drafts from small models were paraphrased and failed the verbatim citation check, so they would always be blocked |

Rules for every prompt: ticket content goes only inside `<ticket>` tags and is declared untrusted; output is strict JSON parsed by code; temperature 0; the prompt file starts with `PROMPT_ID` and `VERSION`, and the version is written to every decision-log row (`prompt_version`).

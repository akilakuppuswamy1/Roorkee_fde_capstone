"""Grounded answer generation.

Two modes, same output contract (ModelOutput JSON validated by guardrails):

* ``llm``        An OpenAI-compatible chat endpoint (OpenRouter, Groq, or a
                 local Ollama/LM Studio server) *selects* which numbered source
                 sentences answer the ticket. It never writes the claims
                 itself, so every sentence in the reply is verbatim from a cited
                 passage. Retries with exponential backoff on 429/5xx/timeouts,
                 caches responses on disk, and opens a circuit breaker after
                 repeated failures so a provider outage cannot stall the run.
* ``extractive`` Deterministic fallback used when no key is configured or the
                 provider is down: ranks source sentences by term overlap with
                 the ticket.

Ticket text is passed only inside <ticket> tags and is described to the model
as untrusted data (prompt-injection separation).
"""
from __future__ import annotations

import hashlib
import html
import json
import os
import re
import socket
import time
from dataclasses import dataclass, field
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[2]
PROMPT_PATH = ROOT / "prompts" / "generation" / "select_sentences_v2.txt"
_TOKEN = re.compile(r"[a-z0-9]+")
_STOP = frozenset("""a an and are as at be been but by can could did do does for from had has have
how i if in into is it its me my no not of on or our so that the their them then there these
they this to was we were what when where which who will with would you your please""".split())
SKIP_SECTIONS = {"symptoms", "common causes"}


def _tokens(text):
    return {t for t in _TOKEN.findall((text or "").lower()) if t not in _STOP and len(t) > 2}


def source_sentences(passage_text: str) -> list[str]:
    """Complete sentences from the Resolution/Notes parts of an article.

    Only sentences the citation validator can match verbatim are returned.
    """
    out, section = [], ""
    for line in passage_text.splitlines():
        s = line.strip()
        if s.startswith("#"):
            section = s.lstrip("#").strip().lower()
            continue
        if not s or section in SKIP_SECTIONS or s.startswith("**"):
            continue
        s = re.sub(r"^(?:\d+\.|[-*])\s+", "", s)
        for sent in re.split(r"(?<=[.!?])\s+", s):
            sent = sent.strip()
            if (len(sent) >= 25 and sent[-1] in ".!?" and "[" not in sent and "]" not in sent):
                pattern = r"(?:\A|(?<=[.!?\n])\s+)" + re.escape(sent) + r"(?=\s|\Z)"
                if re.search(pattern, passage_text):
                    out.append(sent)
    return list(dict.fromkeys(out))


@dataclass
class Draft:
    status: str  # "answer" | "abstain"
    model_json: str
    body: str
    citations: list[str]
    mode: str  # "llm" | "extractive"
    model: str | None = None
    provider_error: str | None = None
    attempts: int = 0
    cached: bool = False
    notes: list[str] = field(default_factory=list)


def _compose(selected: list[tuple[str, str]]) -> tuple[str, list[str]]:
    body = " ".join(f"{s} [{eid}]" for eid, s in selected)
    return body, list(dict.fromkeys(eid for eid, _ in selected))


def extractive(ticket_text: str, passages, max_sentences: int = 3) -> Draft:
    q = _tokens(ticket_text)
    scored = []
    for p_rank, p in enumerate(passages):
        for s_pos, s in enumerate(source_sentences(p.passage_text)):
            overlap = len(q & _tokens(s))
            scored.append((-overlap, p_rank, s_pos, p.evidence_id, s))
    scored = [x for x in sorted(scored) if -x[0] > 0][:max_sentences]
    if not scored:
        j = json.dumps({"status": "abstain", "answer": "", "citations": []})
        return Draft("abstain", j, "", [], "extractive", notes=["no source sentence overlaps the ticket"])
    scored.sort(key=lambda x: (x[1], x[2]))  # keep document order for readability
    body, cites = _compose([(x[3], x[4]) for x in scored])
    j = json.dumps({"status": "answer", "answer": body, "citations": cites})
    return Draft("answer", j, body, cites, "extractive")


class LLMClient:
    """Minimal OpenAI-compatible client with retries, backoff, cache and circuit breaker."""

    def __init__(self, cache_dir: Path | None = None):
        self.base_url = os.environ.get("LLM_BASE_URL", "https://openrouter.ai/api/v1").rstrip("/")
        self.model = os.environ.get("LLM_MODEL", "meta-llama/llama-3.1-8b-instruct")
        self.key = os.environ.get("LLM_API_KEY") or os.environ.get("OPENROUTER_API_KEY") or ""
        self.timeout = float(os.environ.get("LLM_TIMEOUT_SECONDS", "20"))
        self.max_retries = int(os.environ.get("LLM_MAX_RETRIES", "3"))
        self.local = self.base_url.startswith(("http://localhost", "http://127.0.0.1"))
        self.enabled = os.environ.get("LLM_ENABLED", "true").lower() != "false" and (bool(self.key) or self.local)
        self.cache_dir = cache_dir or ROOT / ".cache" / "llm"
        self.consecutive_failures = 0
        self.breaker_threshold = int(os.environ.get("LLM_BREAKER_THRESHOLD", "5"))
        self._sleep = time.sleep
        self._open = urlopen

    @property
    def available(self) -> bool:
        return self.enabled and self.consecutive_failures < self.breaker_threshold

    def complete(self, system: str, user: str) -> tuple[str, int, bool]:
        key = hashlib.sha256(json.dumps([self.base_url, self.model, system, user]).encode()).hexdigest()
        path = self.cache_dir / f"{key}.json"
        if path.exists():
            try:
                return json.loads(path.read_text(encoding="utf-8"))["content"], 0, True
            except Exception:
                pass
        body = json.dumps({"model": self.model, "temperature": 0, "max_tokens": 300,
                           "messages": [{"role": "system", "content": system},
                                        {"role": "user", "content": user}]}).encode()
        headers = {"Content-Type": "application/json"}
        if self.key:
            headers["Authorization"] = "Bearer " + self.key
        last = "UNKNOWN"
        for attempt in range(1, self.max_retries + 1):
            try:
                req = Request(self.base_url + "/chat/completions", data=body, headers=headers, method="POST")
                with self._open(req, timeout=self.timeout) as resp:
                    payload = json.loads(resp.read(256_000).decode("utf-8"))
                content = payload["choices"][0]["message"]["content"]
                if not isinstance(content, str):
                    raise ValueError("no content")
                self.consecutive_failures = 0
                try:
                    self.cache_dir.mkdir(parents=True, exist_ok=True)
                    path.write_text(json.dumps({"content": content}), encoding="utf-8")
                except OSError:
                    pass
                return content, attempt, False
            except HTTPError as exc:
                last = "RATE_LIMITED" if exc.code == 429 else f"HTTP_{exc.code}"
                if exc.code not in (408, 429, 500, 502, 503, 504):
                    break
                retry_after = exc.headers.get("Retry-After") if exc.headers else None
                wait = min(float(retry_after), 10.0) if retry_after and retry_after.isdigit() else 2 ** (attempt - 1)
            except (TimeoutError, socket.timeout):
                last, wait = "TIMEOUT", 2 ** (attempt - 1)
            except URLError as exc:
                last = "TIMEOUT" if isinstance(exc.reason, TimeoutError) else "NETWORK_ERROR"
                wait = 2 ** (attempt - 1)
            except Exception:
                last, wait = "INVALID_PROVIDER_OUTPUT", 0
            if attempt < self.max_retries and wait:
                self._sleep(wait)
        self.consecutive_failures += 1
        raise ProviderError(last, self.max_retries)


class ProviderError(Exception):
    def __init__(self, category, attempts):
        super().__init__(category)
        self.category, self.attempts = category, attempts


def llm_select(client: LLMClient, ticket_subject: str, ticket_body: str, passages) -> Draft:
    numbered, lookup = [], {}
    for p in passages:
        for s in source_sentences(p.passage_text):
            sid = f"S{len(lookup) + 1}"
            lookup[sid] = (p.evidence_id, s)
            numbered.append(f'<sentence id="{sid}" source="{html.escape(p.evidence_id)}">{html.escape(s)}</sentence>')
    system = PROMPT_PATH.read_text(encoding="utf-8")
    user = ("<ticket>" + html.escape(json.dumps({"subject": ticket_subject, "body": ticket_body},
                                                ensure_ascii=False)) + "</ticket>\n" + "\n".join(numbered))
    raw, attempts, cached = client.complete(system, user)
    m = re.search(r"\{.*\}", raw, re.DOTALL)
    if not m:
        raise ValueError("model output is not JSON")
    data = json.loads(m.group(0))
    if data.get("status") not in ("answer", "abstain"):
        raise ValueError("model output has no valid status")
    if data.get("status") != "answer":
        j = json.dumps({"status": "abstain", "answer": "", "citations": []})
        return Draft("abstain", j, "", [], "llm", client.model, attempts=attempts, cached=cached,
                     notes=["model judged the documentation insufficient"])
    ids = [i for i in data.get("sentence_ids", []) if i in lookup][:4]
    if not ids:
        raise ValueError("model selected no valid sentence ids")
    ids.sort(key=lambda i: int(i[1:]))
    body, cites = _compose([lookup[i] for i in ids])
    j = json.dumps({"status": "answer", "answer": body, "citations": cites})
    return Draft("answer", j, body, cites, "llm", client.model, attempts=attempts, cached=cached)


class Generator:
    def __init__(self, client: LLMClient | None = None):
        self.client = client if client is not None else LLMClient()

    def draft(self, ticket, passages) -> Draft:
        if self.client.available:
            try:
                return llm_select(self.client, ticket.subject, ticket.body, passages)
            except ProviderError as exc:
                d = extractive(ticket.text, passages)
                d.provider_error, d.attempts = exc.category, exc.attempts
                d.notes.append(f"provider failed ({exc.category}); used extractive fallback")
                return d
            except Exception as exc:
                d = extractive(ticket.text, passages)
                d.provider_error = "INVALID_PROVIDER_OUTPUT"
                d.notes.append(f"unusable model output ({type(exc).__name__}); used extractive fallback")
                return d
        d = extractive(ticket.text, passages)
        if self.client.enabled:
            d.provider_error = "CIRCUIT_OPEN"
            d.notes.append("provider circuit breaker open; used extractive fallback")
        return d


GREETING = "Hello, thank you for contacting CloudServe Support."
CLOSING = ("If this does not resolve the issue, reply to this message and a member of our "
           "support team will pick it up.")


def render_reply(body: str) -> str:
    return f"{GREETING}\n\n{body}\n\n{CLOSING}"

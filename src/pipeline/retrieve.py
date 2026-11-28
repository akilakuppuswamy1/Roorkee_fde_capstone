"""Retrieval over the documentation corpus (wraps the existing BM25 retriever).

Chunking decision: one passage per article. The 29 articles are short
(symptoms / causes / resolution / notes) and a ticket usually needs the
resolution steps *and* the notes of the same article, so splitting would
separate an answer from its caveats. Recall@3 on development data is ~0.89
with whole articles, which is good enough to keep the simpler design.

Threshold: RETRIEVAL_MIN_SCORE was re-calibrated on development data only
(scripts/calibrate.py). Below it the retriever returns nothing, and the
ticket escalates with reason "no relevant documentation found".
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from src.retrieval.retriever import Retriever


@dataclass
class RetrievalOutcome:
    status: str  # "evidence_found" | "no_relevant_documentation" | "error"
    passages: list = field(default_factory=list)  # RetrievalCandidate objects (qualifying)
    top_candidates: list = field(default_factory=list)  # [{doc_id, evidence_id, score, rank}]
    reason: str = ""


class DocumentRetriever:
    def __init__(self, documentation_path: Path, threshold: float, max_passages: int = 2):
        self.documents = json.loads(Path(documentation_path).read_text(encoding="utf-8"))
        self.retriever = Retriever(self.documents, threshold=threshold, max_evidence=max_passages)
        self.threshold = threshold
        self.doc_ids = {d["doc_id"] for d in self.documents}
        self.review_age = {d["doc_id"]: d.get("last_reviewed_days_ago") for d in self.documents}

    def resolve(self, evidence_id: str):
        return self.retriever.get_evidence(evidence_id)

    def search(self, query: str) -> RetrievalOutcome:
        try:
            res = self.retriever.retrieve(query)
        except Exception as exc:
            return RetrievalOutcome("error", reason=f"retrieval error: {type(exc).__name__}")
        top = [{"doc_id": c.source_document_id, "evidence_id": c.evidence_id,
                "score": round(c.score, 3), "rank": c.rank,
                "last_reviewed_days_ago": self.review_age.get(c.source_document_id)} for c in res.candidates[:5]]
        if res.evidence:
            return RetrievalOutcome("evidence_found", list(res.evidence), top, "")
        best = f" (best score {top[0]['score']} < threshold {self.threshold})" if top else ""
        return RetrievalOutcome("no_relevant_documentation", [], top,
                                "no documentation passage was relevant enough" + best)


def intent_doc_map(training_path: Path, min_share: float = 0.1) -> dict[str, set]:
    """Which articles correct answers for each intent cite, learned from dev labels."""
    rows = json.loads(Path(training_path).read_text(encoding="utf-8"))
    counts: dict[str, Counter] = defaultdict(Counter)
    for r in rows:
        lab = r.get("labels") or {}
        for d in lab.get("expected_doc_ids") or []:
            counts[lab.get("intent")][d] += 1
    out = {}
    for intent, c in counts.items():
        total = sum(c.values())
        out[intent] = {d for d, n in c.items() if n / total >= min_share}
    return out

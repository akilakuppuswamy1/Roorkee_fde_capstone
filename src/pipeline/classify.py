"""Intent and urgency classification with calibrated confidence.

Model: standard-library Naive Bayes trained on development_tickets.json only.
Calibration: temperature fitted by grouped 5-fold cross-validation (tickets
with identical body text are kept in the same fold, because the development
set contains many duplicates and ungrouped CV would overstate accuracy).
The routing confidence threshold is also chosen from those out-of-fold
predictions, never from validation or hidden data.
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path

from .text_model import NaiveBayes

FALLBACK_INTENT = "unclear_request"
TARGET_PRECISION = 0.99  # cumulative out-of-fold intent precision required above the cut


@dataclass
class Classification:
    intent: str
    intent_confidence: float
    urgency: str
    urgency_confidence: float
    alternatives: list[dict] = field(default_factory=list)
    method: str = "naive_bayes_v1"
    fallback_reason: str | None = None


def _text(r: dict) -> str:
    return (r.get("subject") or "") + " . " + (r.get("body") or "")


def _group(body: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (body or "").lower()).strip()


def _softmax(logs: dict, t: float) -> dict:
    m = max(logs.values())
    e = {c: math.exp((s - m) / t) for c, s in logs.items()}
    z = sum(e.values())
    return {c: v / z for c, v in e.items()}


def _grouped_oof(texts, labels, groups, alpha, folds=5):
    ids = {g: i for i, g in enumerate(dict.fromkeys(groups))}
    oof = [None] * len(texts)
    for k in range(folds):
        tr = [i for i in range(len(texts)) if ids[groups[i]] % folds != k]
        te = [i for i in range(len(texts)) if ids[groups[i]] % folds == k]
        nb = NaiveBayes(alpha).fit([texts[i] for i in tr], [labels[i] for i in tr])
        for i in te:
            oof[i] = nb._log_scores(texts[i])
    return oof


def _fit_temperature(oof, labels):
    best, best_nll = 1.0, float("inf")
    for t in [0.5, 1, 1.5, 2, 3, 4, 5, 6, 8, 10, 15, 20, 30, 40, 60]:
        nll = -sum(math.log(max(_softmax(l, t).get(y, 1e-12), 1e-12)) for l, y in zip(oof, labels))
        if nll < best_nll:
            best, best_nll = t, nll
    return best


class TicketClassifier:
    def __init__(self, training_path: Path, alpha: float = 0.3):
        self.alpha = alpha
        self.ready = False
        self.calibration: dict = {}
        try:
            data = json.loads(Path(training_path).read_text(encoding="utf-8"))
            rows = [r for r in data if isinstance(r, dict) and isinstance(r.get("labels"), dict)]
            texts = [_text(r) for r in rows]
            groups = [_group(r.get("body")) for r in rows]
            self.models = {}
            for dim in ("intent", "urgency"):
                labels = [r["labels"][dim] for r in rows]
                oof = _grouped_oof(texts, labels, groups, alpha)
                temp = _fit_temperature(oof, labels)
                self.models[dim] = NaiveBayes(alpha, temp).fit(texts, labels)
                probs = [_softmax(l, temp) for l in oof]
                self.calibration[dim] = {"temperature": temp, "oof": [
                    (max(p, key=p.get), p[max(p, key=p.get)], y) for p, y in zip(probs, labels)]}
            self.intent_threshold = self._choose_threshold(self.calibration["intent"]["oof"])
            self.ready = True
        except Exception as exc:  # defined fallback, never raise
            self.load_error = f"{type(exc).__name__}: {exc}"
            self.intent_threshold = 1.01

    @staticmethod
    def _choose_threshold(oof):
        """Lowest confidence cut at which out-of-fold intent precision >= target."""
        for thr in [x / 100 for x in range(30, 100)]:
            kept = [(p, y) for p, c, y in oof if c >= thr]
            if kept and sum(p == y for p, y in kept) / len(kept) >= TARGET_PRECISION:
                return thr
        return 0.99

    def classify(self, text: str) -> Classification:
        if not self.ready:
            return Classification(FALLBACK_INTENT, 0.0, "medium", 0.0, [], "fallback",
                                  "classifier unavailable: " + getattr(self, "load_error", "unknown"))
        if not text or not text.strip():
            return Classification(FALLBACK_INTENT, 0.0, "medium", 0.0, [], "fallback",
                                  "no text to classify")
        try:
            ip = self.models["intent"].predict_proba(text)
            up = self.models["urgency"].predict_proba(text)
            alts = [{"intent": c, "probability": round(p, 4)} for c, p in ip[:3]]
            return Classification(ip[0][0], round(ip[0][1], 4), up[0][0], round(up[0][1], 4), alts)
        except Exception as exc:
            return Classification(FALLBACK_INTENT, 0.0, "medium", 0.0, [], "fallback",
                                  f"classification error: {type(exc).__name__}")

    def calibration_table(self, dim="intent", bins=5):
        """Confidence band -> observed out-of-fold accuracy (evidence for A3)."""
        out = []
        oof = self.calibration.get(dim, {}).get("oof", [])
        for b in range(bins):
            lo, hi = b / bins, (b + 1) / bins
            sel = [(p == y) for p, c, y in oof if lo <= c < hi or (b == bins - 1 and c == 1.0)]
            if sel:
                out.append({"band": f"{lo:.1f}-{hi:.1f}", "n": len(sel),
                            "mean_confidence": round(sum(c for p, c, y in oof if lo <= c < hi or (b == bins - 1 and c == 1.0)) / len(sel), 3),
                            "observed_accuracy": round(sum(sel) / len(sel), 3)})
        return out

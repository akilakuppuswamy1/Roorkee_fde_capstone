"""Standard-library multinomial Naive Bayes with temperature calibration.

Trained deterministically on the labelled development tickets at start-up.
No third-party ML dependency, so the clean-checkout install stays tiny.
Confidence is the temperature-scaled posterior; the temperature is fitted by
5-fold cross-validation on the development set only, so the reported
confidence tracks observed accuracy (see metrics: calibration / ECE).
"""
from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from typing import Iterable, Sequence

_TOKEN = re.compile(r"[a-z0-9]+")
_STOP = frozenset("""a an and are as at be been but by can could did do does for from had has have
i if in into is it its me my of on or our so that the their them then there these they this to
was we were what when where which who will with would you your please hi hello thanks thank""".split())


def features(text: str) -> list[str]:
    toks = [t for t in _TOKEN.findall((text or "").lower()) if t not in _STOP]
    return toks + [a + "_" + b for a, b in zip(toks, toks[1:])]


class NaiveBayes:
    def __init__(self, alpha: float = 0.3, temperature: float = 1.0):
        self.alpha = alpha
        self.temperature = temperature
        self.classes: list[str] = []

    def fit(self, texts: Sequence[str], labels: Sequence[str]) -> "NaiveBayes":
        self.classes = sorted(set(labels))
        self.prior = Counter(labels)
        self.counts: dict[str, Counter] = defaultdict(Counter)
        for text, label in zip(texts, labels):
            self.counts[label].update(features(text))
        self.vocab = set().union(*self.counts.values()) if self.counts else set()
        self.totals = {c: sum(self.counts[c].values()) for c in self.classes}
        self.n = len(labels)
        return self

    def _log_scores(self, text: str) -> dict[str, float]:
        feats = [f for f in features(text) if f in self.vocab]
        v = len(self.vocab) or 1
        out = {}
        for c in self.classes:
            s = math.log(self.prior[c] / self.n)
            denom = self.totals[c] + self.alpha * v
            cnt = self.counts[c]
            for f in feats:
                s += math.log((cnt[f] + self.alpha) / denom)
            out[c] = s
        return out

    def predict_proba(self, text: str) -> list[tuple[str, float]]:
        """Return (label, probability) sorted by probability desc, ties by label."""
        logs = self._log_scores(text)
        if not logs:
            return []
        m = max(logs.values())
        exps = {c: math.exp((s - m) / self.temperature) for c, s in logs.items()}
        z = sum(exps.values())
        return sorted(((c, e / z) for c, e in exps.items()), key=lambda x: (-x[1], x[0]))


def fit_temperature(texts: Sequence[str], labels: Sequence[str], alpha: float = 0.3,
                    folds: int = 5, grid: Iterable[float] = None) -> tuple[float, list]:
    """Pick the temperature minimising cross-validated negative log-likelihood.

    Returns (temperature, oof) where oof holds (true_label, log_scores) for each
    development ticket, so routing thresholds can also be chosen out-of-fold.
    """
    grid = list(grid or [1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30, 40])
    oof = []
    for k in range(folds):
        tr = [i for i in range(len(texts)) if i % folds != k]
        te = [i for i in range(len(texts)) if i % folds == k]
        nb = NaiveBayes(alpha).fit([texts[i] for i in tr], [labels[i] for i in tr])
        for i in te:
            oof.append((labels[i], nb._log_scores(texts[i])))
    best, best_nll = 1.0, float("inf")
    for t in grid:
        nll = 0.0
        for y, logs in oof:
            m = max(logs.values())
            z = sum(math.exp((s - m) / t) for s in logs.values())
            p = math.exp((logs.get(y, -1e9) - m) / t) / z if y in logs else 1e-9
            nll -= math.log(max(p, 1e-12))
        if nll < best_nll:
            best, best_nll = t, nll
    return best, oof

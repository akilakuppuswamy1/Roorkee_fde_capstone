"""Standard-library BM25 (Okapi, Lucene-style non-negative IDF).

Deterministic by construction: fixed tokenizer, query terms iterated in sorted
order, ties broken by document order key supplied by the caller.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Sequence

K1 = 1.5
B = 0.75

_TOKEN_RE = re.compile(r"[a-z0-9]+")

# Short fixed stopword list. Changing it changes retrieval behaviour and
# therefore requires re-running threshold calibration.
STOPWORDS = frozenset(
    """a an and are as at be been but by can could did do does for from had has have
    he her his how i if in into is it its me my no not of on or our she so that the
    their them then there these they this to was we were what when where which who
    will with would you your""".split()
)


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokens with stopwords removed; no stemming."""
    if not isinstance(text, str):
        return []
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in STOPWORDS]


class BM25Index:
    """Immutable BM25 index over pre-tokenised documents."""

    def __init__(self, tokenized_docs: Sequence[Sequence[str]], k1: float = K1, b: float = B):
        self.k1 = k1
        self.b = b
        self._tf = [Counter(doc) for doc in tokenized_docs]
        self._len = [len(doc) for doc in tokenized_docs]
        self.size = len(self._tf)
        self._avgdl = (sum(self._len) / self.size) if self.size else 0.0
        df: Counter = Counter()
        for tf in self._tf:
            df.update(tf.keys())
        self._idf = {
            term: math.log(1.0 + (self.size - n + 0.5) / (n + 0.5)) for term, n in df.items()
        }

    def scores(self, query_tokens: Sequence[str]) -> list[float]:
        """BM25 score of every document for the unique query terms."""
        out = [0.0] * self.size
        if not self.size:
            return out
        for term in sorted(set(query_tokens)):
            idf = self._idf.get(term)
            if idf is None:
                continue
            for i, tf in enumerate(self._tf):
                f = tf.get(term, 0)
                if not f:
                    continue
                norm = 1.0 - self.b + self.b * (self._len[i] / self._avgdl if self._avgdl else 0.0)
                out[i] += idf * (f * (self.k1 + 1.0)) / (f + self.k1 * norm)
        return out

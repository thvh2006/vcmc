"""BM25 over two analyzers (with and without Vietnamese diacritics), syllable unigrams + bigrams.
Pure numpy, runs offline. Query score = BM25(accented) + w * BM25(unaccented)."""
from __future__ import annotations

import math
from collections import Counter

import numpy as np

from vcmc.rag.parse import Chunk
from vcmc.rag.text import tokens


class BM25:
    def __init__(self, docs: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.tf = [Counter(d) for d in docs]
        self.len = np.array([len(d) for d in docs], float)
        self.avg = float(self.len.mean()) if len(docs) else 0.0
        df = Counter(t for d in docs for t in set(d))
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, q: list[str]) -> np.ndarray:
        s = np.zeros(len(self.tf))
        norm = self.k1 * (1 - self.b + self.b * self.len / (self.avg or 1))
        for t in set(q):
            idf = self.idf.get(t)
            if idf is None:
                continue
            f = np.array([d.get(t, 0) for d in self.tf], float)
            s += idf * f * (self.k1 + 1) / (f + norm)
        return s


class PolicyIndex:
    def __init__(self, chunks: list[Chunk], unaccented_weight: float = 1.0):
        self.chunks = chunks
        self.w = unaccented_weight
        texts = [c.text for c in chunks]
        self.acc = BM25([tokens(t, True) for t in texts])
        self.noacc = BM25([tokens(t, False) for t in texts])

    def search(self, query: str, k: int = 5) -> list[tuple[Chunk, float]]:
        s = self.acc.scores(tokens(query, True)) + self.w * self.noacc.scores(tokens(query, False))
        order = np.argsort(-s)[:k]
        return [(self.chunks[i], float(s[i])) for i in order if s[i] > 0]

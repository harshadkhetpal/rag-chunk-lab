"""BM25 retrieval, from first principles.

BM25 is implemented rather than imported for two reasons. First, the point of this
repo is measuring chunking strategies, and a dependency-free scorer keeps the
experiment reproducible anywhere Python runs. Second, lexical retrieval remains the
baseline every embedding model must beat - knowing exactly what it does is not
optional knowledge for RAG work.

Parameters use the standard defaults (k1=1.5, b=0.75). IDF uses the +1 smoothing
variant so terms present in every chunk score zero instead of negative.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

_TOKEN = re.compile(r"[a-z0-9]+")

_STOP = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "have",
    "in", "is", "it", "its", "of", "on", "or", "that", "the", "to", "was", "were",
    "will", "with", "you", "your",
}


def tokenize(text: str) -> List[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOP]


@dataclass
class SearchHit:
    chunk_index: int      # position in the corpus list passed to the index
    score: float


class BM25Index:
    def __init__(self, chunk_texts: Sequence[str], *, k1: float = 1.5, b: float = 0.75) -> None:
        if not chunk_texts:
            raise ValueError("index needs at least one chunk")
        self.k1 = k1
        self.b = b
        self.docs: List[List[str]] = [tokenize(t) for t in chunk_texts]
        self.doc_len = [len(d) for d in self.docs]
        self.avg_len = sum(self.doc_len) / len(self.doc_len) or 1.0
        self.tf: List[Counter] = [Counter(d) for d in self.docs]
        df: Counter = Counter()
        for d in self.docs:
            for term in set(d):
                df[term] += 1
        n = len(self.docs)
        self.idf: Dict[str, float] = {
            term: math.log(1 + (n - f + 0.5) / (f + 0.5)) for term, f in df.items()
        }

    def score(self, query: str, chunk_index: int) -> float:
        q_terms = tokenize(query)
        tf = self.tf[chunk_index]
        length_norm = 1 - self.b + self.b * (self.doc_len[chunk_index] / self.avg_len)
        total = 0.0
        for term in q_terms:
            if term not in tf:
                continue
            f = tf[term]
            total += self.idf.get(term, 0.0) * (f * (self.k1 + 1)) / (f + self.k1 * length_norm)
        return total

    def search(self, query: str, k: int = 5) -> List[SearchHit]:
        scores = [(i, self.score(query, i)) for i in range(len(self.docs))]
        scores.sort(key=lambda p: (-p[1], p[0]))
        return [SearchHit(i, s) for i, s in scores[:k] if s > 0]

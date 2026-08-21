"""Chunking strategies.

Chunking is the highest-leverage, least-discussed decision in a RAG system: it fixes
what a retriever can possibly return before any model runs. Each strategy here is
deterministic and returns Chunk objects carrying enough provenance (doc id, index,
character span) to trace an answer back to its source - if you cannot cite the span,
you cannot debug the retrieval.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List


@dataclass(frozen=True)
class Chunk:
    doc_id: str
    index: int
    text: str
    start: int          # character offset in the source document
    end: int


_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


def split_sentences(text: str) -> List[str]:
    """Naive sentence splitter. Good enough for policy/manual prose; deliberately
    simple so behaviour is predictable and testable."""
    parts = [s.strip() for s in _SENTENCE_END.split(text)]
    return [s for s in parts if s]


def fixed_chunks(doc_id: str, text: str, *, size: int = 400, overlap: int = 0) -> List[Chunk]:
    """Fixed-size character windows with optional overlap.

    The baseline every RAG tutorial starts with. Fast and simple, but it cuts
    sentences mid-thought, and those cut boundaries are precisely where retrieval
    misses happen - the eval in this repo makes that visible.
    """
    if size <= 0:
        raise ValueError("size must be positive")
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")
    chunks: List[Chunk] = []
    step = size - overlap
    i = 0
    idx = 0
    while i < len(text):
        piece = text[i:i + size]
        if piece.strip():
            chunks.append(Chunk(doc_id, idx, piece, i, min(i + size, len(text))))
            idx += 1
        i += step
    return chunks


def sentence_chunks(doc_id: str, text: str, *, sentences_per_chunk: int = 3,
                    overlap_sentences: int = 1) -> List[Chunk]:
    """Windows of whole sentences with sentence-level overlap.

    Never cuts mid-sentence, so every chunk is readable on its own. The overlap
    keeps facts that straddle a boundary retrievable from both sides.
    """
    if sentences_per_chunk <= 0:
        raise ValueError("sentences_per_chunk must be positive")
    if overlap_sentences >= sentences_per_chunk:
        raise ValueError("overlap must be smaller than the window")
    sents = split_sentences(text)
    chunks: List[Chunk] = []
    step = sentences_per_chunk - overlap_sentences
    idx = 0
    for i in range(0, len(sents), step):
        window = sents[i:i + sentences_per_chunk]
        if not window:
            break
        joined = " ".join(window)
        start = text.find(window[0])
        end = start + len(joined) if start >= 0 else len(text)
        chunks.append(Chunk(doc_id, idx, joined, max(start, 0), min(end, len(text))))
        idx += 1
        if i + sentences_per_chunk >= len(sents):
            break
    return chunks


def paragraph_chunks(doc_id: str, text: str) -> List[Chunk]:
    """One chunk per paragraph (blank-line separated).

    Follows the author's own structure. Works well when documents are written by
    humans with headings and topic-per-paragraph discipline; degrades when a
    paragraph runs long, which the eval also shows.
    """
    chunks: List[Chunk] = []
    offset = 0
    idx = 0
    for para in text.split("\n\n"):
        stripped = para.strip()
        if stripped:
            start = text.find(stripped, offset)
            chunks.append(Chunk(doc_id, idx, stripped, start, start + len(stripped)))
            idx += 1
            offset = start + len(stripped)
    return chunks


STRATEGIES = {
    "fixed": lambda d, t: fixed_chunks(d, t, size=400, overlap=0),
    "fixed_overlap": lambda d, t: fixed_chunks(d, t, size=400, overlap=100),
    "sentence": lambda d, t: sentence_chunks(d, t, sentences_per_chunk=3, overlap_sentences=1),
    "paragraph": lambda d, t: paragraph_chunks(d, t),
}

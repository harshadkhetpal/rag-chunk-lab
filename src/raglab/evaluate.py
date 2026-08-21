"""Evaluate chunking strategies against a golden set of queries.

A golden case is a query plus a substring that the correct chunk must contain
(the "answer span"). A retrieval is a hit when any of the top-k chunks contains
the span. This sidesteps chunk-boundary ambiguity: however a strategy slices the
corpus, either the fact is retrievable or it is not - which is the only thing the
generation stage downstream will care about.

Metrics:
  recall@k  fraction of queries whose span appears in the top-k
  mrr       mean reciprocal rank of the first hit (0 when absent)
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

from .bm25 import BM25Index
from .chunkers import STRATEGIES, Chunk


@dataclass(frozen=True)
class GoldenCase:
    query: str
    answer_span: str
    doc_id: str


def load_corpus(folder: Path) -> Dict[str, str]:
    docs = {}
    for path in sorted(Path(folder).glob("*.md")):
        docs[path.stem] = path.read_text(encoding="utf-8")
    if not docs:
        raise ValueError(f"no .md documents found in {folder}")
    return docs


def load_golden(path: Path) -> List[GoldenCase]:
    cases = []
    for line_no, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        raw = json.loads(line)
        for key in ("query", "answer_span", "doc_id"):
            if key not in raw:
                raise ValueError(f"golden line {line_no}: missing {key!r}")
        cases.append(GoldenCase(raw["query"], raw["answer_span"], raw["doc_id"]))
    if not cases:
        raise ValueError("golden set is empty")
    return cases


def evaluate_strategy(
    strategy: str, docs: Dict[str, str], cases: Sequence[GoldenCase], *, k: int = 5,
) -> Dict[str, float]:
    chunker = STRATEGIES[strategy]
    chunks: List[Chunk] = []
    for doc_id, text in docs.items():
        chunks.extend(chunker(doc_id, text))
    index = BM25Index([c.text for c in chunks])

    hits = 0
    rr_total = 0.0
    for case in cases:
        results = index.search(case.query, k=k)
        rank = 0
        for pos, hit in enumerate(results, 1):
            if case.answer_span in chunks[hit.chunk_index].text:
                rank = pos
                break
        if rank:
            hits += 1
            rr_total += 1.0 / rank
    n = len(cases)
    return {
        "strategy": strategy,
        "chunks": len(chunks),
        f"recall@{k}": round(hits / n, 4),
        "mrr": round(rr_total / n, 4),
    }


def compare_all(docs: Dict[str, str], cases: Sequence[GoldenCase], *, k: int = 5) -> List[Dict]:
    return [evaluate_strategy(name, docs, cases, k=k) for name in STRATEGIES]


def main(argv=None) -> int:
    import argparse
    parser = argparse.ArgumentParser(prog="raglab")
    parser.add_argument("--corpus", type=Path, default=Path("corpus"))
    parser.add_argument("--golden", type=Path, default=Path("corpus/golden.jsonl"))
    parser.add_argument("-k", type=int, default=5)
    args = parser.parse_args(argv)

    docs = load_corpus(args.corpus)
    cases = load_golden(args.golden)
    rows = compare_all(docs, cases, k=args.k)
    key = f"recall@{args.k}"
    print(f"{len(docs)} docs, {len(cases)} golden queries, top-{args.k}\n")
    print(f"{'strategy':<16} {'chunks':>7} {key:>10} {'mrr':>8}")
    for r in sorted(rows, key=lambda r: -r[key]):
        print(f"{r['strategy']:<16} {r['chunks']:>7} {r[key]:>10.3f} {r['mrr']:>8.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

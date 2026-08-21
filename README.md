# rag-chunk-lab

**Chunking is the highest-leverage, least-measured decision in a RAG system.** It fixes
what your retriever can possibly return before any model runs. This repo measures it:
four chunking strategies, a from-scratch BM25 index, a golden set of queries, and a
comparison that runs offline in one command.

```bash
git clone https://github.com/harshadkhetpal/rag-chunk-lab
cd rag-chunk-lab
PYTHONPATH=src python3 -m raglab.evaluate
```

```
3 docs, 10 golden queries, top-5

strategy          chunks   recall@5      mrr
fixed_overlap          9      0.900    0.850
sentence              12      0.900    0.850
paragraph             12      0.900    0.850
fixed                  6      0.800    0.733
```

Same corpus, same queries, same retriever - and plain fixed-size chunking already
loses 10 points of recall to every strategy that respects text structure. The queries
it loses are the ones whose answer span straddles a chunk boundary. That is the whole
argument of this repo, made measurable.

## What's inside

| Piece | Detail |
|---|---|
| **Chunkers** | Fixed-size, fixed with overlap, sentence windows with overlap, paragraph. Each chunk carries doc id and character span, so any answer can be traced to its source |
| **BM25** | Implemented from first principles (k1=1.5, b=0.75, smoothed IDF). No dependencies |
| **Golden set** | JSONL of query + answer-span + source doc. A retrieval is a hit when a top-k chunk contains the span |
| **Metrics** | recall@k and MRR, deterministic |

## Design decisions worth arguing with

**Hits are defined by answer spans, not chunk ids.** Different strategies produce
different chunkings, so "did you retrieve chunk 7" is meaningless across strategies.
"Does a retrieved chunk contain the fact" is the question the generation stage
actually asks, and it makes strategies comparable.

**BM25, not embeddings.** Lexical retrieval is the baseline every embedding model
must beat, it is deterministic, and it needs no API keys - so the experiment runs in
CI forever. The chunking lesson transfers: a fact cut in half embeds as badly as it
tokenizes.

**The corpus is small and committed.** Ten golden queries over three documents is
enough to demonstrate the boundary-loss effect deterministically, and small enough
that a reader can verify every case by hand. Scale changes the numbers, not the
lesson.

**Provenance is mandatory.** Every chunk records its character span. If you cannot
cite where an answer came from, you cannot debug retrieval, and you cannot pass the
audits that production RAG systems face.

## Testing

```bash
PYTHONPATH=src python3 -m pytest tests -q
```

Tests pin the mechanics (overlap really repeats boundary text, sentences never get
cut) and the headline result (overlap never retrieves less than the same windows
without it; structure-aware never loses to naive fixed on this corpus).

## Licence

MIT

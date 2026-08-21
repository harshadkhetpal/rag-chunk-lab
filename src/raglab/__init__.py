"""rag-chunk-lab: measure how chunking strategy changes RAG retrieval quality."""
from .bm25 import BM25Index, tokenize
from .chunkers import STRATEGIES, Chunk, fixed_chunks, paragraph_chunks, sentence_chunks, split_sentences
from .evaluate import GoldenCase, compare_all, evaluate_strategy, load_corpus, load_golden
__version__ = "0.1.0"

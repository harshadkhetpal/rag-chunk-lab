from __future__ import annotations

from pathlib import Path

import pytest

from raglab.bm25 import BM25Index, tokenize
from raglab.chunkers import fixed_chunks, paragraph_chunks, sentence_chunks, split_sentences
from raglab.evaluate import compare_all, evaluate_strategy, load_corpus, load_golden

ROOT = Path(__file__).resolve().parents[1]


class TestChunkers:
    TEXT = "One sentence here. Two follows now. Three is next. Four ends it."

    def test_fixed_chunks_cover_whole_text(self):
        chunks = fixed_chunks("d", self.TEXT, size=20, overlap=0)
        assert chunks[0].start == 0
        assert chunks[-1].end == len(self.TEXT)

    def test_fixed_overlap_repeats_boundary_text(self):
        chunks = fixed_chunks("d", self.TEXT, size=20, overlap=10)
        assert chunks[0].text[-10:] == chunks[1].text[:10]

    def test_overlap_must_be_smaller_than_size(self):
        with pytest.raises(ValueError):
            fixed_chunks("d", self.TEXT, size=10, overlap=10)

    def test_sentence_chunks_never_cut_mid_sentence(self):
        chunks = sentence_chunks("d", self.TEXT, sentences_per_chunk=2, overlap_sentences=1)
        for c in chunks:
            assert c.text.rstrip().endswith("."), c.text

    def test_sentence_overlap_shares_a_sentence(self):
        chunks = sentence_chunks("d", self.TEXT, sentences_per_chunk=2, overlap_sentences=1)
        assert "Two follows now." in chunks[0].text
        assert "Two follows now." in chunks[1].text

    def test_paragraph_chunks_follow_blank_lines(self):
        text = "Para one stays.\n\nPara two stays."
        chunks = paragraph_chunks("d", text)
        assert [c.text for c in chunks] == ["Para one stays.", "Para two stays."]

    def test_split_sentences(self):
        assert split_sentences(self.TEXT) == [
            "One sentence here.", "Two follows now.", "Three is next.", "Four ends it.",
        ]


class TestBM25:
    CORPUS = [
        "refunds are processed within five business days",
        "passwords must be rotated every one hundred eighty days",
        "priority one incidents get a response in fifteen minutes",
    ]

    def test_relevant_chunk_ranks_first(self):
        index = BM25Index(self.CORPUS)
        hits = index.search("refunds processed business days")
        assert hits[0].chunk_index == 0

    def test_rare_terms_outweigh_common_ones(self):
        index = BM25Index(self.CORPUS)
        # 'days' appears in two chunks, 'refunds' in one - the refund chunk must win.
        hits = index.search("refunds days")
        assert hits[0].chunk_index == 0

    def test_no_match_returns_empty(self):
        index = BM25Index(self.CORPUS)
        assert index.search("bananas zeppelin") == []

    def test_stopwords_are_ignored(self):
        assert "the" not in tokenize("the refund of the day")


class TestEvaluation:
    def setup_method(self):
        self.docs = load_corpus(ROOT / "corpus")
        self.cases = load_golden(ROOT / "corpus" / "golden.jsonl")

    def test_corpus_and_golden_load(self):
        assert len(self.docs) == 3
        assert len(self.cases) == 10

    def test_metrics_are_deterministic(self):
        a = evaluate_strategy("sentence", self.docs, self.cases)
        b = evaluate_strategy("sentence", self.docs, self.cases)
        assert a == b

    def test_all_strategies_produce_sane_metrics(self):
        for row in compare_all(self.docs, self.cases):
            assert 0.0 <= row["recall@5"] <= 1.0
            assert 0.0 <= row["mrr"] <= row["recall@5"] + 1e-9

    def test_overlap_recovers_boundary_losses(self):
        fixed = evaluate_strategy("fixed", self.docs, self.cases)
        overlap = evaluate_strategy("fixed_overlap", self.docs, self.cases)
        assert overlap["recall@5"] >= fixed["recall@5"], (
            "overlap should never retrieve less than the same windows without it"
        )

    def test_structure_aware_beats_naive_fixed_here(self):
        fixed = evaluate_strategy("fixed", self.docs, self.cases)
        sentence = evaluate_strategy("sentence", self.docs, self.cases)
        assert sentence["recall@5"] >= fixed["recall@5"]

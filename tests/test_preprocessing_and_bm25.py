"""Tests for tokenization, sentence splitting, and Okapi BM25 retrieval."""

from __future__ import annotations

from evidencelens.data.scifact_loader import build_documents_from_dict, split_sentences
from evidencelens.retrieval.bm25 import BM25Retriever
from evidencelens.retrieval.preprocessing import tokenize


def test_tokenize_preserves_biomedical_tokens_and_negations() -> None:
    tokens = tokenize("Vitamin D did NOT prevent miR-145 myocardial infarction!")
    assert "vitamin" in tokens
    assert "d" in tokens
    assert "not" in tokens
    assert "mir" in tokens
    assert "145" in tokens
    assert "did" not in tokens

    tokens_no_neg = tokenize(
        "Vitamin D did not prevent infarction",
        remove_stopwords=True,
        keep_negations=False,
    )
    assert "not" not in tokens_no_neg


def test_split_sentences_protects_abbreviations_and_decimals() -> None:
    abstract = (
        "Dr. Smith et al. observed RR=0.88 (p < 0.05) in 12.5% of cohorts. "
        "However, Fig. 2 shows no reduction in mortality! "
        "Does supplementation help? Yes."
    )
    sents = split_sentences(abstract)
    assert len(sents) == 4
    assert sents[0].startswith("Dr. Smith et al.")
    assert "0.88" in sents[0]
    assert sents[1].startswith("However, Fig. 2")


def test_bm25_retriever_ranking_and_edge_cases() -> None:
    raw = {
        "101": {
            "title": "Vitamin D supplementation",
            "text": "Vitamin D supplementation reduced myocardial infarction risk in adults.",
        },
        "102": {
            "title": "Deep learning in pathology",
            "text": "Convolutional neural networks classify histopathology slides.",
        },
        "103": {
            "title": "Aspirin therapy",
            "text": "Low dose aspirin prevents cardiovascular events in diabetic patients.",
        },
    }
    corpus = build_documents_from_dict(raw)
    bm25 = BM25Retriever(corpus, k1=1.5, b=0.75)

    hits = bm25.retrieve("Vitamin D myocardial infarction", top_k=3)
    assert len(hits) == 1
    assert hits[0].doc_id == "101"
    assert hits[0].rank == 1
    assert hits[0].score > 0.0

    # Empty or stopword-only or OOV queries return cleanly without crashing.
    assert bm25.retrieve("", top_k=5) == []
    assert bm25.retrieve("the and of", top_k=5) == []
    assert bm25.retrieve("quantumchromodynamics", top_k=5) == []

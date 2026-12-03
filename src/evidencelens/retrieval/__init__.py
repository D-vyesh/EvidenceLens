"""Retrieval components: preprocessing, BM25, Dense+FAISS, and RRF."""

from evidencelens.retrieval.base import (
    BaseRetriever,
    EvidenceSentence,
    HybridCandidate,
    ScoredDoc,
    SearchHit,
    SearchResponse,
)
from evidencelens.retrieval.bm25 import BM25Retriever
from evidencelens.retrieval.dense import DenseRetriever, SentenceTransformerEncoder, TextEncoder
from evidencelens.retrieval.preprocessing import STOPWORDS, tokenize
from evidencelens.retrieval.rrf import reciprocal_rank_fusion

__all__ = [
    "BM25Retriever",
    "BaseRetriever",
    "DenseRetriever",
    "EvidenceSentence",
    "HybridCandidate",
    "STOPWORDS",
    "ScoredDoc",
    "SearchHit",
    "SearchResponse",
    "SentenceTransformerEncoder",
    "TextEncoder",
    "reciprocal_rank_fusion",
    "tokenize",
]

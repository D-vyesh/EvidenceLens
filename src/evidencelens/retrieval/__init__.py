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
from evidencelens.retrieval.dhr import (
    DHREncoder,
    DHRRetriever,
    DHRScoredDoc,
    aggregate_lexical,
    densify_lexical,
)
from evidencelens.retrieval.preprocessing import STOPWORDS, tokenize
from evidencelens.retrieval.rrf import reciprocal_rank_fusion

__all__ = [
    "BM25Retriever",
    "BaseRetriever",
    "DHREncoder",
    "DHRRetriever",
    "DHRScoredDoc",
    "DenseRetriever",
    "EvidenceSentence",
    "HybridCandidate",
    "STOPWORDS",
    "ScoredDoc",
    "SearchHit",
    "SearchResponse",
    "SentenceTransformerEncoder",
    "TextEncoder",
    "aggregate_lexical",
    "densify_lexical",
    "reciprocal_rank_fusion",
    "tokenize",
]

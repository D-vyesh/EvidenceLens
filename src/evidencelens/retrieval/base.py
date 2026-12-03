"""Shared retrieval interfaces and result dataclasses."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol


@dataclass(frozen=True)
class ScoredDoc:
    """Single-retriever ranking entry."""

    doc_id: str
    score: float
    rank: int


@dataclass(frozen=True)
class HybridCandidate:
    """Fused RRF candidate preserving rank provenance from each base ranker."""

    doc_id: str
    rrf_score: float
    rank: int
    bm25_rank: int | None = None
    bm25_score: float | None = None
    dense_rank: int | None = None
    dense_score: float | None = None


@dataclass(frozen=True)
class EvidenceSentence:
    """Candidate evidence sentence extracted from a retrieved abstract."""

    index: int
    text: str
    score: float
    semantic_score: float
    lexical_score: float
    highlighted_html: str


@dataclass(frozen=True)
class SearchHit:
    """Complete search result entry returned to callers and UI."""

    rank: int
    doc_id: str
    title: str
    abstract: str
    score: float
    mode: str
    bm25_rank: int | None = None
    bm25_score: float | None = None
    dense_rank: int | None = None
    dense_score: float | None = None
    rrf_score: float | None = None
    dhr_lexical_score: float | None = None
    dhr_semantic_score: float | None = None
    evidence_sentences: list[EvidenceSentence] = field(default_factory=list)
    all_sentences: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class SearchResponse:
    """End-to-end EvidenceLens query response."""

    claim: str
    mode: str
    hits: list[SearchHit]
    retrieval_ms: float
    evidence_ms: float
    total_ms: float


class BaseRetriever(Protocol):
    """Uniform retriever interface for Stage 1 rankers."""

    def retrieve(self, query: str, top_k: int = 10) -> list[ScoredDoc]:
        """Return the top-k scored documents ordered descending by score."""
        ...

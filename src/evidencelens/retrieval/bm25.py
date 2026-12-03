"""Sparse lexical retrieval using Okapi BM25."""

from __future__ import annotations

from typing import Mapping, Sequence

from rank_bm25 import BM25Okapi

from evidencelens.data.scifact_loader import SciFactDocument
from evidencelens.retrieval.base import ScoredDoc
from evidencelens.retrieval.preprocessing import tokenize


class BM25Retriever:
    """Okapi BM25 retriever over scientific titles and abstracts."""

    def __init__(
        self,
        corpus: Mapping[str, SciFactDocument],
        k1: float = 1.5,
        b: float = 0.75,
        remove_stopwords: bool = True,
        keep_negations: bool = True,
    ) -> None:
        self.k1 = k1
        self.b = b
        self.remove_stopwords = remove_stopwords
        self.keep_negations = keep_negations

        self.doc_ids: list[str] = list(corpus.keys())
        self._tokenized_docs: list[list[str]] = [
            tokenize(
                corpus[doc_id].full_text,
                remove_stopwords=remove_stopwords,
                keep_negations=keep_negations,
            )
            for doc_id in self.doc_ids
        ]

        non_empty = any(len(tokens) > 0 for tokens in self._tokenized_docs)
        self._bm25: BM25Okapi | None = (
            BM25Okapi(self._tokenized_docs, k1=k1, b=b)
            if self.doc_ids and non_empty
            else None
        )

    def retrieve(self, query: str, top_k: int = 10) -> list[ScoredDoc]:
        """Rank documents by BM25 score and return positive-scoring top-k hits."""
        if top_k <= 0 or self._bm25 is None:
            return []

        query_tokens = tokenize(
            query,
            remove_stopwords=self.remove_stopwords,
            keep_negations=self.keep_negations,
        )
        if not query_tokens:
            return []

        scores = self._bm25.get_scores(query_tokens)
        scored_pairs = [
            (self.doc_ids[idx], float(score))
            for idx, score in enumerate(scores)
            if score > 0.0
        ]
        scored_pairs.sort(key=lambda item: (-item[1], item[0]))

        return [
            ScoredDoc(doc_id=doc_id, score=score, rank=rank)
            for rank, (doc_id, score) in enumerate(scored_pairs[:top_k], start=1)
        ]

    def retrieve_batch(
        self,
        queries: Mapping[str, str] | Sequence[tuple[str, str]],
        top_k: int = 100,
    ) -> dict[str, list[ScoredDoc]]:
        """Retrieve ranked lists for multiple queries."""
        items = queries.items() if isinstance(queries, Mapping) else queries
        return {qid: self.retrieve(text, top_k=top_k) for qid, text in items}

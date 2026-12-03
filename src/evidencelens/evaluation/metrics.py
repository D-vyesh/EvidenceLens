"""Formal Information Retrieval evaluation metrics (nDCG@K, Recall@K, MRR@K)."""

from __future__ import annotations

import math
from typing import Mapping, Sequence


def _dedupe_top_k(ranked_doc_ids: Sequence[str], k: int) -> list[str]:
    if k <= 0:
        return []
    seen: set[str] = set()
    top_docs: list[str] = []
    for doc_id in ranked_doc_ids:
        if doc_id not in seen:
            seen.add(doc_id)
            top_docs.append(doc_id)
            if len(top_docs) >= k:
                break
    return top_docs


def _positive_qrels(qrels_for_query: Mapping[str, int]) -> dict[str, int]:
    return {doc_id: int(rel) for doc_id, rel in qrels_for_query.items() if rel > 0}


def recall_at_k(
    ranked_doc_ids: Sequence[str],
    qrels_for_query: Mapping[str, int],
    k: int = 10,
) -> float:
    """Proportion of relevant documents retrieved in the top-k positions."""
    positives = _positive_qrels(qrels_for_query)
    if not positives or k <= 0:
        return 0.0
    hits = sum(1 for doc_id in _dedupe_top_k(ranked_doc_ids, k) if doc_id in positives)
    return hits / len(positives)


def mrr_at_k(
    ranked_doc_ids: Sequence[str],
    qrels_for_query: Mapping[str, int],
    k: int = 10,
) -> float:
    """Reciprocal rank of the first relevant document in top-k (0.0 if none)."""
    positives = _positive_qrels(qrels_for_query)
    if not positives or k <= 0:
        return 0.0
    for rank, doc_id in enumerate(_dedupe_top_k(ranked_doc_ids, k), start=1):
        if doc_id in positives:
            return 1.0 / rank
    return 0.0


def dcg_at_k(
    ranked_doc_ids: Sequence[str],
    qrels_for_query: Mapping[str, int],
    k: int = 10,
) -> float:
    """Discounted Cumulative Gain at cutoff k using standard 2^rel - 1 gain."""
    positives = _positive_qrels(qrels_for_query)
    if not positives or k <= 0:
        return 0.0
    dcg = 0.0
    for rank, doc_id in enumerate(_dedupe_top_k(ranked_doc_ids, k), start=1):
        rel = positives.get(doc_id, 0)
        if rel > 0:
            dcg += ((2**rel) - 1.0) / math.log2(rank + 1.0)
    return dcg


def ndcg_at_k(
    ranked_doc_ids: Sequence[str],
    qrels_for_query: Mapping[str, int],
    k: int = 10,
) -> float:
    """Normalized Discounted Cumulative Gain at cutoff k."""
    positives = _positive_qrels(qrels_for_query)
    if not positives or k <= 0:
        return 0.0
    actual = dcg_at_k(ranked_doc_ids, positives, k=k)
    ideal_rels = sorted(positives.values(), reverse=True)[:k]
    idcg = sum(
        ((2**rel) - 1.0) / math.log2(rank + 1.0)
        for rank, rel in enumerate(ideal_rels, start=1)
    )
    return actual / idcg if idcg > 0.0 else 0.0


def evaluate_per_query(
    rankings: Mapping[str, Sequence[str]],
    qrels: Mapping[str, Mapping[str, int]],
    ks: Sequence[int] = (10,),
) -> dict[str, dict[str, float]]:
    """Compute per-query IR metrics for all queries that have positive qrels."""
    per_query: dict[str, dict[str, float]] = {}
    for qid, rels in qrels.items():
        positives = _positive_qrels(rels)
        if not positives:
            continue
        ranked = rankings.get(qid, ())
        scores: dict[str, float] = {}
        for k in ks:
            scores[f"ndcg@{k}"] = ndcg_at_k(ranked, positives, k=k)
            scores[f"recall@{k}"] = recall_at_k(ranked, positives, k=k)
            scores[f"mrr@{k}"] = mrr_at_k(ranked, positives, k=k)
        per_query[qid] = scores
    return per_query


def evaluate_rankings(
    rankings: Mapping[str, Sequence[str]],
    qrels: Mapping[str, Mapping[str, int]],
    ks: Sequence[int] = (5, 10, 20),
) -> dict[str, float]:
    """Compute mean IR metrics across all evaluated queries."""
    per_query = evaluate_per_query(rankings, qrels, ks=ks)
    if not per_query:
        return {
            f"{metric}@{k}": 0.0
            for k in ks
            for metric in ("ndcg", "recall", "mrr")
        }

    metric_names = list(next(iter(per_query.values())).keys())
    n_queries = len(per_query)
    return {
        name: round(sum(row[name] for row in per_query.values()) / n_queries, 6)
        for name in metric_names
    }

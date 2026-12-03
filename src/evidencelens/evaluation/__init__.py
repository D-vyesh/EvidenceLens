"""IR evaluation metrics and benchmarking harnesses."""

from evidencelens.evaluation.metrics import (
    dcg_at_k,
    evaluate_per_query,
    evaluate_rankings,
    mrr_at_k,
    ndcg_at_k,
    recall_at_k,
)

__all__ = [
    "dcg_at_k",
    "evaluate_per_query",
    "evaluate_rankings",
    "mrr_at_k",
    "ndcg_at_k",
    "recall_at_k",
]

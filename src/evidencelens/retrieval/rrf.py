"""Reciprocal Rank Fusion (RRF) for combining sparse and dense rankings."""

from __future__ import annotations

from collections import defaultdict
from typing import Mapping, Sequence

from evidencelens.retrieval.base import HybridCandidate, ScoredDoc


def reciprocal_rank_fusion(
    ranked_lists: Mapping[str, Sequence[ScoredDoc]],
    weights: Mapping[str, float] | None = None,
    k: int = 60,
    top_k: int | None = 10,
) -> list[HybridCandidate]:
    """
    Fuse multiple ranked document lists via weighted Reciprocal Rank Fusion:
        RRF(d) = sum_m w_m / (k + rank_m(d))
    """
    if k < 0:
        raise ValueError(f"RRF smoothing constant k must be >= 0, got {k}")

    scores: dict[str, float] = defaultdict(float)
    best_rank: dict[str, int] = {}
    provenance: dict[str, dict[str, tuple[int, float]]] = defaultdict(dict)

    for model_name, hits in ranked_lists.items():
        weight = 1.0 if weights is None else float(weights.get(model_name, 1.0))
        if weight == 0.0:
            continue
        for fallback_rank, hit in enumerate(hits, start=1):
            rank = hit.rank if hit.rank > 0 else fallback_rank
            scores[hit.doc_id] += weight / (k + rank)
            provenance[hit.doc_id][model_name] = (rank, hit.score)
            if hit.doc_id not in best_rank or rank < best_rank[hit.doc_id]:
                best_rank[hit.doc_id] = rank

    ordered = sorted(
        scores.items(),
        key=lambda item: (-item[1], best_rank[item[0]], item[0]),
    )
    if top_k is not None:
        ordered = ordered[:top_k]

    fused: list[HybridCandidate] = []
    for final_rank, (doc_id, rrf_score) in enumerate(ordered, start=1):
        prov = provenance[doc_id]
        bm25_info = prov.get("bm25")
        dense_info = prov.get("dense")
        fused.append(
            HybridCandidate(
                doc_id=doc_id,
                rrf_score=float(rrf_score),
                rank=final_rank,
                bm25_rank=bm25_info[0] if bm25_info else None,
                bm25_score=bm25_info[1] if bm25_info else None,
                dense_rank=dense_info[0] if dense_info else None,
                dense_score=dense_info[1] if dense_info else None,
            )
        )
    return fused

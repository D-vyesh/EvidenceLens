"""Tests for Reciprocal Rank Fusion (RRF) scoring and rank provenance."""

from __future__ import annotations

import math
import pytest

from evidencelens.retrieval.base import ScoredDoc
from evidencelens.retrieval.rrf import reciprocal_rank_fusion


def test_rrf_standard_and_weighted_fusion() -> None:
    bm25_list = [
        ScoredDoc(doc_id="A", score=12.0, rank=1),
        ScoredDoc(doc_id="B", score=9.0, rank=2),
        ScoredDoc(doc_id="C", score=4.0, rank=3),
    ]
    dense_list = [
        ScoredDoc(doc_id="C", score=0.91, rank=1),
        ScoredDoc(doc_id="A", score=0.82, rank=2),
        ScoredDoc(doc_id="D", score=0.75, rank=3),
    ]

    fused = reciprocal_rank_fusion(
        {"bm25": bm25_list, "dense": dense_list}, k=60, top_k=4
    )
    assert [c.doc_id for c in fused] == ["A", "C", "B", "D"]
    assert math.isclose(fused[0].rrf_score, (1 / 61) + (1 / 62), rel_tol=1e-9)
    assert fused[0].bm25_rank == 1 and fused[0].dense_rank == 2
    assert fused[2].bm25_rank == 2 and fused[2].dense_rank is None

    # Heavily weighting dense lifts C (#1 in dense, #3 in bm25) above A (#2 in dense, #1 in bm25).
    weighted = reciprocal_rank_fusion(
        {"bm25": bm25_list, "dense": dense_list},
        weights={"bm25": 0.2, "dense": 0.8},
        k=60,
        top_k=2,
    )
    assert weighted[0].doc_id == "C"
    assert math.isclose(weighted[0].rrf_score, (0.2 / 63) + (0.8 / 61), rel_tol=1e-9)


def test_rrf_negative_k_raises() -> None:
    with pytest.raises(ValueError):
        reciprocal_rank_fusion({"bm25": []}, k=-1)

"""Tests for IR evaluation metrics and parity with pytrec_eval."""

from __future__ import annotations

import math
import pytrec_eval

from evidencelens.evaluation.metrics import (
    evaluate_rankings,
    mrr_at_k,
    ndcg_at_k,
    recall_at_k,
)


def test_hand_computed_metrics() -> None:
    qrels = {"d1": 1, "d3": 1}
    ranked = ["d1", "d9", "d3", "d4", "d5"]

    assert recall_at_k(ranked, qrels, k=5) == 1.0
    assert recall_at_k(ranked, qrels, k=2) == 0.5
    assert mrr_at_k(ranked, qrels, k=5) == 1.0

    # d1 at rank 1 (1/log2(2)=1.0) + d3 at rank 3 (1/log2(4)=0.5) = 1.5
    # Ideal: rank 1 + rank 2 = 1.0 + 1/log2(3)
    expected_ndcg = 1.5 / (1.0 + 1.0 / math.log2(3.0))
    assert math.isclose(ndcg_at_k(ranked, qrels, k=5), expected_ndcg, rel_tol=1e-6)

    # Duplicate doc_id in ranking should never inflate recall or DCG.
    assert recall_at_k(["d1", "d1", "d1"], qrels, k=3) == 0.5


def test_parity_with_pytrec_eval() -> None:
    qrels = {
        "q1": {"d1": 1, "d3": 1},
        "q2": {"d2": 1, "d5": 1, "d7": 1},
        "q3": {"d9": 1},
    }
    rankings = {
        "q1": ["d1", "d2", "d3", "d4", "d5"],
        "q2": ["d8", "d2", "d9", "d5", "d10"],
        "q3": ["d1", "d2", "d3", "d4", "d5"],
    }

    ours = evaluate_rankings(rankings, qrels, ks=(5, 10))

    run = {
        qid: {doc_id: float(len(docs) - idx) for idx, doc_id in enumerate(docs)}
        for qid, docs in rankings.items()
    }
    evaluator = pytrec_eval.RelevanceEvaluator(
        qrels, {"ndcg_cut_5", "ndcg_cut_10", "recall_5", "recall_10", "recip_rank"}
    )
    trec = evaluator.evaluate(run)
    trec_ndcg5 = sum(v["ndcg_cut_5"] for v in trec.values()) / len(trec)
    trec_ndcg10 = sum(v["ndcg_cut_10"] for v in trec.values()) / len(trec)
    trec_rec5 = sum(v["recall_5"] for v in trec.values()) / len(trec)
    trec_rec10 = sum(v["recall_10"] for v in trec.values()) / len(trec)

    assert math.isclose(ours["ndcg@5"], trec_ndcg5, abs_tol=1e-5)
    assert math.isclose(ours["ndcg@10"], trec_ndcg10, abs_tol=1e-5)
    assert math.isclose(ours["recall@5"], trec_rec5, abs_tol=1e-5)
    assert math.isclose(ours["recall@10"], trec_rec10, abs_tol=1e-5)
    assert math.isclose(ours["mrr@10"], (1.0 + 0.5 + 0.0) / 3.0, abs_tol=1e-5)

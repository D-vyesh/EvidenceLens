"""Validation sweep, held-out benchmark runner, and report exporter."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import time
from typing import Mapping, Sequence

import numpy as np

from evidencelens.data.scifact_loader import SciFactSplit
from evidencelens.evaluation.metrics import evaluate_per_query, evaluate_rankings
from evidencelens.retrieval.base import ScoredDoc
from evidencelens.retrieval.bm25 import BM25Retriever
from evidencelens.retrieval.dense import DenseRetriever
from evidencelens.retrieval.dhr import DHRRetriever, DHRScoredDoc
from evidencelens.retrieval.rrf import reciprocal_rank_fusion


@dataclass(frozen=True)
class MethodBenchmark:
    """Metrics and latency summary for one retrieval configuration."""

    name: str
    metrics: dict[str, float]
    mean_latency_ms: float
    p95_latency_ms: float
    num_queries: int


def timed_bm25_rankings(
    retriever: BM25Retriever,
    queries: Mapping[str, str],
    top_k: int = 100,
) -> tuple[dict[str, list[ScoredDoc]], float, float]:
    """Execute BM25 retrieval per query and measure mean/p95 per-query latency."""
    results: dict[str, list[ScoredDoc]] = {}
    latencies_ms: list[float] = []
    for qid, text in queries.items():
        t0 = time.perf_counter()
        results[qid] = retriever.retrieve(text, top_k=top_k)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
    mean_ms = float(np.mean(latencies_ms)) if latencies_ms else 0.0
    p95_ms = float(np.percentile(latencies_ms, 95)) if latencies_ms else 0.0
    return results, mean_ms, p95_ms


def timed_dense_rankings(
    retriever: DenseRetriever,
    queries: Mapping[str, str],
    top_k: int = 100,
    measure_per_query_latency: bool = True,
) -> tuple[dict[str, list[ScoredDoc]], float, float]:
    """Execute dense FAISS retrieval (batched for evaluation + optional per-query latency probe)."""
    batch_results = retriever.retrieve_batch(queries, top_k=top_k)
    if not measure_per_query_latency or not queries:
        return batch_results, 0.0, 0.0

    # Measure real end-to-end single-query latency on up to 50 representative queries (CPU-friendly).
    sample_items = list(queries.items())[:50]
    latencies_ms: list[float] = []
    for _, text in sample_items:
        t0 = time.perf_counter()
        retriever.retrieve(text, top_k=top_k)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
    mean_ms = float(np.mean(latencies_ms))
    p95_ms = float(np.percentile(latencies_ms, 95))
    return batch_results, mean_ms, p95_ms


def timed_dhr_rankings(
    retriever: DHRRetriever,
    queries: Mapping[str, str],
    top_k: int = 100,
    *,
    lamb: float | None = None,
    measure_per_query_latency: bool = True,
) -> tuple[dict[str, list[DHRScoredDoc]], float, float]:
    """Execute DHR retrieval (batched evaluation + representative single-query latency)."""
    batch_results = retriever.retrieve_batch(queries, top_k=top_k, lamb=lamb)
    if not measure_per_query_latency or not queries:
        return batch_results, 0.0, 0.0

    sample_items = list(queries.items())[:50]
    latencies_ms: list[float] = []
    for _, text in sample_items:
        t0 = time.perf_counter()
        retriever.retrieve(text, top_k=top_k, lamb=lamb)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
    return batch_results, float(np.mean(latencies_ms)), float(np.percentile(latencies_ms, 95))


def run_rrf_fusion(
    bm25_runs: Mapping[str, list[ScoredDoc]],
    dense_runs: Mapping[str, list[ScoredDoc]],
    *,
    rrf_k: int = 60,
    w_bm25: float = 1.0,
    w_dense: float = 1.0,
    fusion_depth: int = 100,
    eval_top_k: int = 20,
) -> tuple[dict[str, list[str]], float]:
    """Fuse precomputed BM25 and Dense runs via RRF and return doc ID rankings + mean fusion ms."""
    fused_rankings: dict[str, list[str]] = {}
    t0 = time.perf_counter()
    for qid in bm25_runs.keys():
        candidates = reciprocal_rank_fusion(
            ranked_lists={
                "bm25": bm25_runs[qid][:fusion_depth],
                "dense": dense_runs[qid][:fusion_depth],
            },
            weights={"bm25": w_bm25, "dense": w_dense},
            k=rrf_k,
            top_k=eval_top_k,
        )
        fused_rankings[qid] = [c.doc_id for c in candidates]
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    mean_fusion_ms = elapsed_ms / max(1, len(bm25_runs))
    return fused_rankings, mean_fusion_ms


def paired_win_loss_summary(
    hybrid_rankings: Mapping[str, Sequence[str]],
    baseline_rankings: Mapping[str, Sequence[str]],
    qrels: Mapping[str, Mapping[str, int]],
    metric: str = "ndcg@10",
    k: int = 10,
) -> dict[str, int]:
    """Count per-query wins, ties, and losses of hybrid over a single baseline."""
    h_pq = evaluate_per_query(hybrid_rankings, qrels, ks=(k,))
    b_pq = evaluate_per_query(baseline_rankings, qrels, ks=(k,))
    wins = ties = losses = 0
    for qid in h_pq:
        h_val = h_pq[qid][metric]
        b_val = b_pq[qid][metric]
        if h_val > b_val + 1e-9:
            wins += 1
        elif b_val > h_val + 1e-9:
            losses += 1
        else:
            ties += 1
    return {"wins": wins, "ties": ties, "losses": losses}


def collect_qualitative_examples(
    split: SciFactSplit,
    bm25_rankings: Mapping[str, Sequence[str]],
    dense_rankings: Mapping[str, Sequence[str]],
    hybrid_rankings: Mapping[str, Sequence[str]],
    limit: int = 5,
) -> list[dict[str, object]]:
    """Find illustrative claims where Hybrid beats or matches the better single retriever."""
    h_pq = evaluate_per_query(hybrid_rankings, split.qrels, ks=(10,))
    b_pq = evaluate_per_query(bm25_rankings, split.qrels, ks=(10,))
    d_pq = evaluate_per_query(dense_rankings, split.qrels, ks=(10,))

    scored_gains: list[tuple[float, str]] = []
    for qid in h_pq:
        best_single = max(b_pq[qid]["ndcg@10"], d_pq[qid]["ndcg@10"])
        gain = h_pq[qid]["ndcg@10"] - best_single
        scored_gains.append((gain, qid))
    scored_gains.sort(key=lambda item: (-item[0], item[1]))

    examples: list[dict[str, object]] = []
    for gain, qid in scored_gains[:limit]:
        relevant_ids = [did for did, rel in split.qrels[qid].items() if rel > 0]
        target_doc_id = relevant_ids[0] if relevant_ids else None
        examples.append(
            {
                "query_id": qid,
                "claim": split.queries[qid],
                "relevant_doc_ids": relevant_ids,
                "relevant_title": split.corpus[target_doc_id].title
                if target_doc_id and target_doc_id in split.corpus
                else "",
                "bm25_ndcg10": round(b_pq[qid]["ndcg@10"], 4),
                "dense_ndcg10": round(d_pq[qid]["ndcg@10"], 4),
                "hybrid_ndcg10": round(h_pq[qid]["ndcg@10"], 4),
                "gain_over_best_single": round(gain, 4),
            }
        )
    return examples


def to_doc_id_rankings(runs: Mapping[str, list[ScoredDoc]]) -> dict[str, list[str]]:
    """Strip scores from ScoredDoc lists to plain ordered doc_id lists."""
    return {qid: [hit.doc_id for hit in hits] for qid, hits in runs.items()}


def format_evaluation_markdown(report: dict[str, object]) -> str:
    """Render a clean Markdown summary table from a test_evaluation.json payload."""
    lines = [
        "# EvidenceLens Benchmark Evaluation Summary",
        "",
        f"- **Dataset:** BEIR SciFact (`{report['dataset_split']}` split, "
        f"{report['num_corpus_docs']} abstracts, {report['num_queries']} queries)",
        f"- **Locked BM25 Config:** `k1={report['locked_config']['bm25']['k1']}`, "
        f"`b={report['locked_config']['bm25']['b']}`, "
        f"`remove_stopwords={report['locked_config']['bm25']['remove_stopwords']}`",
        f"- **Locked Dense Model:** `{report['locked_config']['dense']['model_name']}` "
        f"(`{report['locked_config']['dense']['index_type']}`)",
        *(
            [
                f"- **Locked DHR Model (`10.1145/3582426`):** `{report['locked_config']['dhr']['model_name']}` "
                f"(`variant={report['locked_config']['dhr']['variant']}`, "
                f"`lamb={report['locked_config']['dhr']['lamb']}`, "
                f"`gip_rerank_k={report['locked_config']['dhr']['gip_rerank_k']}`)"
            ]
            if report["locked_config"].get("dhr")
            else []
        ),
        f"- **Locked RRF Config:** `k={report['locked_config']['rrf']['k']}`, "
        f"`w_bm25={report['locked_config']['rrf']['w_bm25']}`, "
        f"`w_dense={report['locked_config']['rrf']['w_dense']}`, "
        f"`fusion_depth={report['locked_config']['rrf']['fusion_depth']}`",
        "",
        "## Retrieval Method Comparison (Held-Out Test Split)",
        "",
        "| Method | nDCG@10 | Recall@10 | MRR@10 | nDCG@5 | Recall@20 | Mean Latency (ms/q) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in report["methods"]:
        m = row["metrics"]
        lines.append(
            f"| {row['name']} | {m['ndcg@10']:.4f} | {m['recall@10']:.4f} | "
            f"{m['mrr@10']:.4f} | {m['ndcg@5']:.4f} | {m['recall@20']:.4f} | "
            f"{row['mean_latency_ms']:.2f} |"
        )

    lines.extend(
        [
            "",
            "## Paired Per-Query Analysis (nDCG@10)",
            "",
            *[
                f"- **{label}:** {counts}"
                for label, counts in report["paired"].items()
            ],
            "",
            "## Illustrative Claims Where Hybrid RRF Improves Over Single Rankers",
            "",
        ]
    )
    for ex in report["qualitative_examples"]:
        lines.append(
            f"- **Claim (`{ex['query_id']}`):** {ex['claim']}  \n"
            f"  Relevant paper: *{ex['relevant_title']}* | "
            f"BM25 nDCG@10=`{ex['bm25_ndcg10']}`, Dense=`{ex['dense_ndcg10']}`, "
            f"Hybrid=`{ex['hybrid_ndcg10']}`"
        )
    return "\n".join(lines) + "\n"


def save_json_report(payload: dict[str, object], path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return out


def benchmark_method(
    name: str,
    rankings: Mapping[str, Sequence[str]],
    qrels: Mapping[str, Mapping[str, int]],
    ks: Sequence[int],
    mean_latency_ms: float,
    p95_latency_ms: float,
) -> dict[str, object]:
    """Compute metrics and package into a JSON-serializable MethodBenchmark dict."""
    metrics = evaluate_rankings(rankings, qrels, ks=ks)
    bench = MethodBenchmark(
        name=name,
        metrics=metrics,
        mean_latency_ms=round(mean_latency_ms, 3),
        p95_latency_ms=round(p95_latency_ms, 3),
        num_queries=len(qrels),
    )
    return asdict(bench)

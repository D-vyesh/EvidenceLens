"""Run locked EvidenceLens evaluation (BM25 vs Dense vs Hybrid RRF) on held-out SciFact test split."""

from __future__ import annotations

import argparse

from evidencelens.config import load_config, resolve_path
from evidencelens.data.scifact_loader import ensure_scifact_downloaded, load_scifact_split
from evidencelens.evaluation.evaluator import (
    benchmark_method,
    collect_qualitative_examples,
    format_evaluation_markdown,
    paired_win_loss_summary,
    run_rrf_fusion,
    save_json_report,
    timed_bm25_rankings,
    timed_dense_rankings,
    to_doc_id_rankings,
)
from evidencelens.retrieval.bm25 import BM25Retriever
from evidencelens.retrieval.dense import DenseRetriever, SentenceTransformerEncoder


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate locked EvidenceLens config on SciFact test split.")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/locked.yaml",
        help="Locked config YAML path (falls back to configs/default.yaml if specified).",
    )
    args = parser.parse_args()

    cfg_path = resolve_path(args.config)
    if not cfg_path.exists():
        cfg_path = resolve_path("configs/default.yaml")
    cfg = load_config(cfg_path)

    dataset_dir = ensure_scifact_downloaded(
        data_dir=resolve_path(cfg.dataset.data_dir), url=cfg.dataset.url
    )
    test_split = load_scifact_split(dataset_dir, split=cfg.dataset.test_split)
    artifacts_dir = resolve_path(cfg.dense.artifacts_dir)
    reports_dir = resolve_path(cfg.evaluation.reports_dir)
    ks = tuple(cfg.evaluation.ks)
    depth = max(max(ks), cfg.rrf.fusion_depth)

    print(
        f"Evaluating locked config ({cfg_path.name}) on split '{test_split.name}' "
        f"({len(test_split.corpus)} docs, {len(test_split.queries)} queries)..."
    )

    bm25 = BM25Retriever(
        test_split.corpus,
        k1=cfg.bm25.k1,
        b=cfg.bm25.b,
        remove_stopwords=cfg.bm25.remove_stopwords,
        keep_negations=cfg.bm25.keep_negations,
    )
    bm25_runs, bm25_mean_ms, bm25_p95_ms = timed_bm25_rankings(
        bm25, test_split.queries, top_k=depth
    )
    bm25_rankings = to_doc_id_rankings(bm25_runs)

    active_spec = cfg.dense.active_model
    encoder = SentenceTransformerEncoder(active_spec, batch_size=cfg.dense.batch_size)
    dense = DenseRetriever.from_corpus(
        test_split.corpus,
        encoder,
        index_type=cfg.dense.index_type,
        ivf_nlist=cfg.dense.ivf_nlist,
        ivf_nprobe=cfg.dense.ivf_nprobe,
        cache_dir=artifacts_dir,
        show_progress=True,
    )
    dense_runs, dense_mean_ms, dense_p95_ms = timed_dense_rankings(
        dense, test_split.queries, top_k=depth, measure_per_query_latency=True
    )
    dense_rankings = to_doc_id_rankings(dense_runs)

    hybrid_rankings, fusion_mean_ms = run_rrf_fusion(
        bm25_runs,
        dense_runs,
        rrf_k=cfg.rrf.k,
        w_bm25=cfg.rrf.w_bm25,
        w_dense=cfg.rrf.w_dense,
        fusion_depth=cfg.rrf.fusion_depth,
        eval_top_k=max(ks),
    )

    methods = [
        benchmark_method(
            "BM25 (Okapi)",
            bm25_rankings,
            test_split.qrels,
            ks,
            bm25_mean_ms,
            bm25_p95_ms,
        ),
        benchmark_method(
            f"Dense ({active_spec.model_name})",
            dense_rankings,
            test_split.qrels,
            ks,
            dense_mean_ms,
            dense_p95_ms,
        ),
        benchmark_method(
            "Hybrid RRF (BM25 + Dense)",
            hybrid_rankings,
            test_split.qrels,
            ks,
            bm25_mean_ms + dense_mean_ms + fusion_mean_ms,
            bm25_p95_ms + dense_p95_ms + fusion_mean_ms,
        ),
    ]

    report = {
        "dataset_split": test_split.name,
        "num_corpus_docs": len(test_split.corpus),
        "num_queries": len(test_split.queries),
        "locked_config": {
            "bm25": {
                "k1": cfg.bm25.k1,
                "b": cfg.bm25.b,
                "remove_stopwords": cfg.bm25.remove_stopwords,
            },
            "dense": {
                "model_key": cfg.dense.active_model_key,
                "model_name": active_spec.model_name,
                "index_type": cfg.dense.index_type,
            },
            "rrf": {
                "k": cfg.rrf.k,
                "w_bm25": cfg.rrf.w_bm25,
                "w_dense": cfg.rrf.w_dense,
                "fusion_depth": cfg.rrf.fusion_depth,
            },
        },
        "methods": methods,
        "paired": {
            "hybrid_vs_bm25": paired_win_loss_summary(
                hybrid_rankings, bm25_rankings, test_split.qrels
            ),
            "hybrid_vs_dense": paired_win_loss_summary(
                hybrid_rankings, dense_rankings, test_split.qrels
            ),
        },
        "qualitative_examples": collect_qualitative_examples(
            test_split, bm25_rankings, dense_rankings, hybrid_rankings, limit=5
        ),
    }

    json_path = save_json_report(report, reports_dir / "test_evaluation.json")
    md_path = reports_dir / "evaluation_summary.md"
    md_path.write_text(format_evaluation_markdown(report), encoding="utf-8")

    print("\n=== Held-Out Test Split Results ===")
    for row in methods:
        m = row["metrics"]
        print(
            f"{row['name']:42s} | nDCG@10={m['ndcg@10']:.4f} | "
            f"Recall@10={m['recall@10']:.4f} | MRR@10={m['mrr@10']:.4f} | "
            f"{row['mean_latency_ms']:.2f} ms/q"
        )
    print(f"\nSaved JSON report -> {json_path}")
    print(f"Saved Markdown    -> {md_path}")


if __name__ == "__main__":
    main()

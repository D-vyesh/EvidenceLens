"""Tune BM25, compare Dense and DHR (castorini/dhr) models, and select RRF weights on validation."""

from __future__ import annotations

import argparse
from copy import deepcopy

from evidencelens.config import load_config, resolve_path, save_config
from evidencelens.data.scifact_loader import ensure_scifact_downloaded, load_scifact_split
from evidencelens.evaluation.evaluator import (
    run_rrf_fusion,
    save_json_report,
    timed_bm25_rankings,
    timed_dense_rankings,
    timed_dhr_rankings,
    to_doc_id_rankings,
)
from evidencelens.evaluation.metrics import evaluate_rankings
from evidencelens.retrieval.bm25 import BM25Retriever
from evidencelens.retrieval.dense import DenseRetriever, SentenceTransformerEncoder
from evidencelens.retrieval.dhr import DHREncoder, DHRRetriever


def _ranking_key(metrics: dict[str, float]) -> tuple[float, float, float]:
    return (metrics["ndcg@10"], metrics["recall@10"], metrics["mrr@10"])


def main() -> None:
    parser = argparse.ArgumentParser(description="Run EvidenceLens validation hyperparameter selection.")
    parser.add_argument("--config", type=str, default=None, help="Base config YAML path.")
    parser.add_argument(
        "--locked-out",
        type=str,
        default="configs/locked.yaml",
        help="Output YAML path for locked winning parameters.",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    dataset_dir = ensure_scifact_downloaded(
        data_dir=resolve_path(cfg.dataset.data_dir), url=cfg.dataset.url
    )
    val_split = load_scifact_split(dataset_dir, split=cfg.dataset.validation_split)
    artifacts_dir = resolve_path(cfg.dense.artifacts_dir)
    dhr_dir = resolve_path(cfg.dhr.artifacts_dir)
    reports_dir = resolve_path(cfg.evaluation.reports_dir)
    ks = tuple(cfg.evaluation.ks)

    print(
        f"Validation split '{val_split.name}': {len(val_split.corpus)} docs, "
        f"{len(val_split.queries)} queries",
        flush=True,
    )

    # 1. BM25 parameter grid search
    bm25_trials = []
    best_bm25 = None
    best_bm25_runs = None
    for k1 in (0.9, 1.2, 1.5):
        for b in (0.4, 0.75):
            for remove_sw in (True, False):
                bm25 = BM25Retriever(
                    val_split.corpus,
                    k1=k1,
                    b=b,
                    remove_stopwords=remove_sw,
                    keep_negations=cfg.bm25.keep_negations,
                )
                runs, mean_ms, _ = timed_bm25_rankings(bm25, val_split.queries, top_k=200)
                metrics = evaluate_rankings(to_doc_id_rankings(runs), val_split.qrels, ks=ks)
                trial = {
                    "k1": k1,
                    "b": b,
                    "remove_stopwords": remove_sw,
                    "mean_latency_ms": round(mean_ms, 3),
                    "metrics": metrics,
                }
                bm25_trials.append(trial)
                if best_bm25 is None or _ranking_key(metrics) > _ranking_key(best_bm25["metrics"]):
                    best_bm25 = trial
                    best_bm25_runs = runs

    assert best_bm25 is not None and best_bm25_runs is not None
    print(
        f"[Validation] Best BM25: k1={best_bm25['k1']}, b={best_bm25['b']}, "
        f"stop={best_bm25['remove_stopwords']} -> nDCG@10={best_bm25['metrics']['ndcg@10']:.4f}",
        flush=True,
    )

    # 2. Dense bi-encoder comparison
    dense_trials = []
    best_dense = None
    best_dense_runs = None
    for key, spec in cfg.dense.models.items():
        encoder = SentenceTransformerEncoder(spec, batch_size=cfg.dense.batch_size)
        dense = DenseRetriever.from_corpus(
            val_split.corpus,
            encoder,
            index_type=cfg.dense.index_type,
            ivf_nlist=cfg.dense.ivf_nlist,
            ivf_nprobe=cfg.dense.ivf_nprobe,
            cache_dir=artifacts_dir,
            show_progress=True,
        )
        runs, mean_ms, _ = timed_dense_rankings(
            dense, val_split.queries, top_k=200, measure_per_query_latency=True
        )
        metrics = evaluate_rankings(to_doc_id_rankings(runs), val_split.qrels, ks=ks)
        trial = {
            "model_key": key,
            "model_name": spec.model_name,
            "mean_latency_ms": round(mean_ms, 3),
            "metrics": metrics,
        }
        dense_trials.append(trial)
        print(
            f"[Validation] Dense [{key}] ({spec.model_name}): "
            f"nDCG@10={metrics['ndcg@10']:.4f}, Recall@10={metrics['recall@10']:.4f}",
            flush=True,
        )
        if best_dense is None or _ranking_key(metrics) > _ranking_key(best_dense["metrics"]):
            best_dense = trial
            best_dense_runs = runs

    assert best_dense is not None and best_dense_runs is not None
    print(f"[Validation] Winning Dense Encoder: {best_dense['model_key']} ({best_dense['model_name']})", flush=True)

    # 3. Hybrid RRF tuning
    rrf_trials = []
    best_rrf = None
    for rrf_k in (20, 60):
        for w_bm25, w_dense in ((1.0, 1.0), (0.4, 0.6), (0.3, 0.7), (0.6, 0.4)):
            for depth in (50, 100, 200):
                fused, mean_ms = run_rrf_fusion(
                    best_bm25_runs,
                    best_dense_runs,
                    rrf_k=rrf_k,
                    w_bm25=w_bm25,
                    w_dense=w_dense,
                    fusion_depth=depth,
                    eval_top_k=max(ks),
                )
                metrics = evaluate_rankings(fused, val_split.qrels, ks=ks)
                trial = {
                    "k": rrf_k,
                    "w_bm25": w_bm25,
                    "w_dense": w_dense,
                    "fusion_depth": depth,
                    "mean_fusion_ms": round(mean_ms, 3),
                    "metrics": metrics,
                }
                rrf_trials.append(trial)
                if best_rrf is None or _ranking_key(metrics) > _ranking_key(best_rrf["metrics"]):
                    best_rrf = trial

    assert best_rrf is not None
    print(
        f"[Validation] Best RRF: k={best_rrf['k']}, w_bm25={best_rrf['w_bm25']}, "
        f"w_dense={best_rrf['w_dense']}, depth={best_rrf['fusion_depth']} -> "
        f"nDCG@10={best_rrf['metrics']['ndcg@10']:.4f}, "
        f"Recall@10={best_rrf['metrics']['recall@10']:.4f}, "
        f"MRR@10={best_rrf['metrics']['mrr@10']:.4f}",
        flush=True,
    )

    # 4. castorini/dhr (DOI 10.1145/3582426) comparison across models and lambda
    dhr_trials = []
    best_dhr = None
    if cfg.dhr.enabled:
        for key, spec in cfg.dhr.models.items():
            dhr_encoder = DHREncoder(
                spec, batch_size=cfg.dhr.batch_size, max_length=spec.max_length
            )
            dhr = DHRRetriever.from_corpus(
                val_split.corpus,
                dhr_encoder,
                lamb=cfg.dhr.lamb,
                gip_rerank_k=cfg.dhr.gip_rerank_k,
                cache_dir=dhr_dir,
                show_progress=True,
            )
            for lamb in (0.5, 1.0, 1.5):
                runs, mean_ms, _ = timed_dhr_rankings(
                    dhr,
                    val_split.queries,
                    top_k=200,
                    lamb=lamb,
                    measure_per_query_latency=(lamb == 1.0),
                )
                metrics = evaluate_rankings(to_doc_id_rankings(runs), val_split.qrels, ks=ks)
                trial = {
                    "model_key": key,
                    "model_name": spec.model_name,
                    "variant": spec.variant,
                    "lamb": lamb,
                    "mean_latency_ms": round(mean_ms, 3),
                    "metrics": metrics,
                }
                dhr_trials.append(trial)
                print(
                    f"[Validation] DHR [{key}] ({spec.model_name}, lamb={lamb}): "
                    f"nDCG@10={metrics['ndcg@10']:.4f}, Recall@10={metrics['recall@10']:.4f}",
                    flush=True,
                )
                if best_dhr is None or _ranking_key(metrics) > _ranking_key(best_dhr["metrics"]):
                    best_dhr = trial

        if best_dhr is not None:
            print(
                f"[Validation] Winning DHR Config: {best_dhr['model_key']} "
                f"({best_dhr['model_name']}, lamb={best_dhr['lamb']})",
                flush=True,
            )

    # 5. Lock winning configuration and export validation report
    locked = deepcopy(cfg)
    locked.bm25.k1 = float(best_bm25["k1"])
    locked.bm25.b = float(best_bm25["b"])
    locked.bm25.remove_stopwords = bool(best_bm25["remove_stopwords"])
    locked.dense.active_model_key = str(best_dense["model_key"])
    locked.rrf.k = int(best_rrf["k"])
    locked.rrf.w_bm25 = float(best_rrf["w_bm25"])
    locked.rrf.w_dense = float(best_rrf["w_dense"])
    locked.rrf.fusion_depth = int(best_rrf["fusion_depth"])
    if best_dhr is not None:
        locked.dhr.active_model_key = str(best_dhr["model_key"])
        locked.dhr.lamb = float(best_dhr["lamb"])

    locked_path = save_config(locked, args.locked_out)
    val_report = {
        "dataset_split": val_split.name,
        "num_corpus_docs": len(val_split.corpus),
        "num_queries": len(val_split.queries),
        "bm25_trials": bm25_trials,
        "best_bm25": best_bm25,
        "dense_trials": dense_trials,
        "best_dense": best_dense,
        "rrf_trials": rrf_trials,
        "best_rrf": best_rrf,
        "dhr_trials": dhr_trials,
        "best_dhr": best_dhr,
        "locked_config_path": str(locked_path),
    }
    report_path = save_json_report(val_report, reports_dir / "validation_results.json")
    print(f"Saved validation results -> {report_path}", flush=True)
    print(f"Saved locked config      -> {locked_path}", flush=True)


if __name__ == "__main__":
    main()

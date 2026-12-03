"""Pre-build and cache FAISS dense indexes and castorini/dhr indexes."""

from __future__ import annotations

import argparse
import time

from evidencelens.config import load_config, resolve_path
from evidencelens.data.scifact_loader import ensure_scifact_downloaded, load_scifact_corpus
from evidencelens.retrieval.dense import DenseRetriever, SentenceTransformerEncoder
from evidencelens.retrieval.dhr import DHREncoder, DHRRetriever


def main() -> None:
    parser = argparse.ArgumentParser(description="Build and cache Dense & DHR retrieval indexes.")
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config file.")
    parser.add_argument(
        "--models",
        nargs="*",
        default=None,
        help="Optional dense model keys from config.dense.models (defaults to all configured).",
    )
    parser.add_argument(
        "--dhr-models",
        nargs="*",
        default=None,
        help="Optional DHR model keys from config.dhr.models (defaults to all configured).",
    )
    parser.add_argument("--skip-dense", action="store_true", help="Skip SentenceTransformer indexes.")
    parser.add_argument("--skip-dhr", action="store_true", help="Skip castorini/dhr indexes.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    dataset_dir = ensure_scifact_downloaded(
        data_dir=resolve_path(cfg.dataset.data_dir), url=cfg.dataset.url
    )
    corpus = load_scifact_corpus(dataset_dir)

    if not args.skip_dense:
        artifacts_dir = resolve_path(cfg.dense.artifacts_dir)
        target_keys = args.models if args.models else list(cfg.dense.models.keys())
        for key in target_keys:
            if key not in cfg.dense.models:
                raise KeyError(
                    f"Unknown model key '{key}'. Available: {list(cfg.dense.models.keys())}"
                )
            spec = cfg.dense.models[key]
            t0 = time.perf_counter()
            print(f"Building/loading Dense FAISS index for [{key}] ({spec.model_name})...", flush=True)
            encoder = SentenceTransformerEncoder(spec, batch_size=cfg.dense.batch_size)
            retriever = DenseRetriever.from_corpus(
                corpus,
                encoder,
                index_type=cfg.dense.index_type,
                ivf_nlist=cfg.dense.ivf_nlist,
                ivf_nprobe=cfg.dense.ivf_nprobe,
                cache_dir=artifacts_dir,
                show_progress=True,
            )
            elapsed = time.perf_counter() - t0
            print(
                f"  Ready in {elapsed:.1f}s | shape={retriever.embeddings.shape} | "
                f"index={retriever.index_type} | cache={artifacts_dir}",
                flush=True,
            )

    if not args.skip_dhr and cfg.dhr.enabled:
        dhr_dir = resolve_path(cfg.dhr.artifacts_dir)
        dhr_keys = args.dhr_models if args.dhr_models else list(cfg.dhr.models.keys())
        for key in dhr_keys:
            if key not in cfg.dhr.models:
                raise KeyError(
                    f"Unknown DHR model key '{key}'. Available: {list(cfg.dhr.models.keys())}"
                )
            spec = cfg.dhr.models[key]
            t0 = time.perf_counter()
            print(
                f"Building/loading DHR index for [{key}] ({spec.model_name}, variant={spec.variant})...",
                flush=True,
            )
            dhr_encoder = DHREncoder(
                spec, batch_size=cfg.dhr.batch_size, max_length=spec.max_length
            )
            dhr_retriever = DHRRetriever.from_corpus(
                corpus,
                dhr_encoder,
                lamb=cfg.dhr.lamb,
                gip_rerank_k=cfg.dhr.gip_rerank_k,
                cache_dir=dhr_dir,
                show_progress=True,
            )
            elapsed = time.perf_counter() - t0
            print(
                f"  Ready in {elapsed:.1f}s | lex={dhr_retriever.lex_values.shape} | "
                f"sem={dhr_retriever.sem_vecs.shape} | cache={dhr_dir}",
                flush=True,
            )


if __name__ == "__main__":
    main()

"""Pre-build and cache FAISS dense indexes for configured SentenceTransformer models."""

from __future__ import annotations

import argparse
import time

from evidencelens.config import load_config, resolve_path
from evidencelens.data.scifact_loader import ensure_scifact_downloaded, load_scifact_corpus
from evidencelens.retrieval.dense import DenseRetriever, SentenceTransformerEncoder


def main() -> None:
    parser = argparse.ArgumentParser(description="Build and cache FAISS dense indexes.")
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config file.")
    parser.add_argument(
        "--models",
        nargs="*",
        default=None,
        help="Optional model keys from config.dense.models (defaults to all configured).",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    dataset_dir = ensure_scifact_downloaded(
        data_dir=resolve_path(cfg.dataset.data_dir), url=cfg.dataset.url
    )
    corpus = load_scifact_corpus(dataset_dir)
    artifacts_dir = resolve_path(cfg.dense.artifacts_dir)

    target_keys = args.models if args.models else list(cfg.dense.models.keys())
    for key in target_keys:
        if key not in cfg.dense.models:
            raise KeyError(f"Unknown model key '{key}'. Available: {list(cfg.dense.models.keys())}")
        spec = cfg.dense.models[key]
        t0 = time.perf_counter()
        print(f"Building/loading FAISS index for [{key}] ({spec.model_name})...")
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
            f"index={retriever.index_type} | cache={artifacts_dir}"
        )


if __name__ == "__main__":
    main()

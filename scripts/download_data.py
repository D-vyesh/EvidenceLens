"""Download BEIR SciFact and verify corpus, split counts, and qrel coverage."""

from __future__ import annotations

import argparse

from evidencelens.config import load_config, resolve_path
from evidencelens.data.scifact_loader import (
    ensure_scifact_downloaded,
    load_scifact_corpus,
    load_scifact_split,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and verify BEIR SciFact dataset.")
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config file.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    data_dir = resolve_path(cfg.dataset.data_dir)
    dataset_dir = ensure_scifact_downloaded(data_dir=data_dir, url=cfg.dataset.url)

    corpus = load_scifact_corpus(dataset_dir)
    val_split = load_scifact_split(dataset_dir, split=cfg.dataset.validation_split, corpus=corpus)
    test_split = load_scifact_split(dataset_dir, split=cfg.dataset.test_split, corpus=corpus)

    overlap_qids = set(val_split.queries) & set(test_split.queries)
    all_qrel_docs = {
        did
        for split in (val_split, test_split)
        for rels in split.qrels.values()
        for did in rels
    }
    covered_docs = sum(1 for did in all_qrel_docs if did in corpus)

    print(f"Dataset directory: {dataset_dir}")
    print(f"Corpus abstracts:  {len(corpus)}")
    print(f"Validation split ({val_split.name}): {len(val_split.queries)} queries")
    print(f"Test split ({test_split.name}):       {len(test_split.queries)} queries")
    print(f"Split query overlap: {len(overlap_qids)}")
    print(f"Qrel doc coverage:   {covered_docs}/{len(all_qrel_docs)} ({100.0 * covered_docs / max(1, len(all_qrel_docs)):.1f}%)")


if __name__ == "__main__":
    main()

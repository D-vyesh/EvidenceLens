"""Data ingestion and corpus utilities for BEIR SciFact."""

from evidencelens.data.scifact_loader import (
    SciFactDocument,
    SciFactSplit,
    build_documents_from_dict,
    ensure_scifact_downloaded,
    load_scifact_corpus,
    load_scifact_split,
    split_sentences,
)

__all__ = [
    "SciFactDocument",
    "SciFactSplit",
    "build_documents_from_dict",
    "ensure_scifact_downloaded",
    "load_scifact_corpus",
    "load_scifact_split",
    "split_sentences",
]

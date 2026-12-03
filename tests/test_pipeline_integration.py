"""End-to-end integration tests for EvidenceLensEngine."""

from __future__ import annotations

import numpy as np
import pytest

from evidencelens.config import AppConfig
from evidencelens.data.scifact_loader import build_documents_from_dict
from evidencelens.pipeline import EvidenceLensEngine
from evidencelens.retrieval.dense import l2_normalize


class IntegrationMockEncoder:
    """Encoder aligned with medical synonyms while struggling slightly with rare gene IDs."""

    model_name = "mock/integration-encoder"
    dim = 4

    def encode(self, texts, *, is_query: bool = False, show_progress: bool = False):
        rows = []
        for t in texts:
            low = t.lower()
            v = np.array([0.05, 0.05, 0.05, 0.05], dtype=np.float32)
            if any(w in low for w in ("heart attack", "myocardial infarction", "cardiovascular")):
                v[0] += 1.0
            if any(w in low for w in ("vitamin d", "cholecalciferol")):
                v[1] += 1.0
            if any(w in low for w in ("pathology", "cancer", "tumor")):
                v[2] += 1.0
            if "microrna" in low or "smooth muscle" in low:
                v[3] += 1.0
            rows.append(v)
        return l2_normalize(np.vstack(rows))


def _sample_corpus():
    return build_documents_from_dict(
        {
            "101": {
                "title": "Cholecalciferol and cardiovascular events",
                "text": (
                    "We studied elderly cohorts over five years. "
                    "High dose cholecalciferol significantly reduced myocardial infarction incidence."
                ),
            },
            "102": {
                "title": "MicroRNA-145 in vascular tissue",
                "text": (
                    "Vascular tissue expresses multiple non-coding RNAs. "
                    "Upregulation of miR-145 inhibits smooth muscle proliferation."
                ),
            },
            "103": {
                "title": "MicroRNA-21 in vascular tissue",
                "text": (
                    "Vascular tissue remodeling was profiled in vitro. "
                    "MicroRNA-21 correlates with smooth muscle hypertrophy."
                ),
            },
            "104": {
                "title": "Deep learning for pathology",
                "text": "Convolutional models classify cancer tissue images.",
            },
        }
    )


def test_engine_hybrid_resolves_vocabulary_gap_and_exact_terms() -> None:
    cfg = AppConfig()
    cfg.rrf.fusion_depth = 10
    engine = EvidenceLensEngine.from_corpus(
        _sample_corpus(), config=cfg, encoder=IntegrationMockEncoder()
    )

    # Vocabulary mismatch query: no exact overlap for "heart attack" or "vitamin d" in doc 101 ("cholecalciferol" / "myocardial infarction").
    res_syn = engine.search("Vitamin D prevents heart attack", mode="hybrid", top_k=2)
    assert res_syn.hits[0].doc_id == "101"
    assert res_syn.hits[0].dense_rank == 1
    assert res_syn.hits[0].evidence_sentences[0].index == 1
    assert res_syn.total_ms >= 0.0

    # Exact rare term query: BM25 separates miR-145 from miR-21 cleanly while Dense ties/blurs them.
    res_gene = engine.search("miR-145 smooth muscle proliferation", mode="hybrid", top_k=2)
    assert res_gene.hits[0].doc_id == "102"
    assert res_gene.hits[0].bm25_rank == 1

    # Single-mode queries work and return consistent schemas.
    bm25_only = engine.search("miR-145", mode="bm25", top_k=1)
    assert bm25_only.hits[0].doc_id == "102"
    assert bm25_only.hits[0].rrf_score is None

    dense_only = engine.search("heart attack", mode="dense", top_k=1)
    assert dense_only.hits[0].doc_id == "101"
    assert dense_only.hits[0].bm25_rank is None


def test_engine_invalid_mode_and_empty_query() -> None:
    engine = EvidenceLensEngine.from_corpus(
        _sample_corpus(), encoder=IntegrationMockEncoder()
    )
    empty = engine.search("   ", mode="hybrid", top_k=5)
    assert empty.hits == []

    with pytest.raises(ValueError):
        engine.search("vitamin D", mode="invalid_mode")  # type: ignore[arg-type]

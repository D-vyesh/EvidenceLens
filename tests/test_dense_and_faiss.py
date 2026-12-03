"""Tests for dense embeddings, FAISS indexing, and disk cache validation."""

from __future__ import annotations

from pathlib import Path
import numpy as np

from evidencelens.config import DenseModelSpec
from evidencelens.data.scifact_loader import build_documents_from_dict
from evidencelens.retrieval.dense import (
    DenseRetriever,
    SentenceTransformerEncoder,
    l2_normalize,
)


class DeterministicSemanticEncoder:
    """Offline mock encoder mapping biomedical concepts into shared semantic subspaces."""

    model_name = "mock/scientific-biencoder"
    dim = 4

    def encode(self, texts, *, is_query: bool = False, show_progress: bool = False):
        vecs = []
        for text in texts:
            low = text.lower()
            v = np.array([0.05, 0.05, 0.05, 0.05], dtype=np.float32)
            if any(k in low for k in ("heart attack", "myocardial infarction", "cardiac")):
                v[0] += 1.0
            if any(k in low for k in ("vitamin d", "cholecalciferol")):
                v[1] += 1.0
            if any(k in low for k in ("pathology", "neural", "cnn")):
                v[2] += 1.0
            if any(k in low for k in ("gene", "mir-145", "vascular")):
                v[3] += 1.0
            vecs.append(v)
        return l2_normalize(np.vstack(vecs))


def test_l2_normalize_handles_zero_vectors() -> None:
    arr = np.array([[3.0, 4.0], [0.0, 0.0]], dtype=np.float32)
    normed = l2_normalize(arr)
    assert np.isclose(np.linalg.norm(normed[0]), 1.0)
    assert np.allclose(normed[1], [0.0, 0.0])


def test_dense_retriever_flat_ivf_and_cache(tmp_path: Path) -> None:
    raw = {
        "d1": {
            "title": "Cholecalciferol trial",
            "text": "High dose cholecalciferol reduces myocardial infarction recurrence.",
        },
        "d2": {
            "title": "Pathology imaging",
            "text": "Neural networks classify tissue slides.",
        },
        "d3": {
            "title": "Vascular microRNA",
            "text": "MicroRNA gene miR-145 regulates smooth muscle.",
        },
    }
    corpus = build_documents_from_dict(raw)
    encoder = DeterministicSemanticEncoder()

    retriever = DenseRetriever.from_corpus(
        corpus, encoder, index_type="flat", cache_dir=tmp_path
    )
    hits = retriever.retrieve("heart attack vitamin D", top_k=3)
    assert hits[0].doc_id == "d1"
    assert hits[0].score > hits[1].score

    # Verify cache directory files exist and load cleanly.
    cache_subdirs = list(tmp_path.iterdir())
    assert len(cache_subdirs) == 1
    assert (cache_subdirs[0] / "faiss.index").exists()

    # Load from cache using a failing encoder to prove embeddings aren't re-encoded.
    class FailOnDocEncodeEncoder(DeterministicSemanticEncoder):
        def encode(self, texts, *, is_query: bool = False, show_progress: bool = False):
            if not is_query:
                raise AssertionError("Should load document embeddings from cache!")
            return super().encode(texts, is_query=is_query, show_progress=show_progress)

    reloaded = DenseRetriever.from_corpus(
        corpus, FailOnDocEncodeEncoder(), index_type="flat", cache_dir=tmp_path
    )
    reloaded_hits = reloaded.retrieve("heart attack vitamin D", top_k=1)
    assert reloaded_hits[0].doc_id == "d1"

    # Mutating corpus invalidates fingerprint and triggers rebuild.
    raw["d4"] = {"title": "Extra paper", "text": "New abstract text."}
    corpus2 = build_documents_from_dict(raw)
    rebuilt = DenseRetriever.from_corpus(
        corpus2, encoder, index_type="ivf", ivf_nlist=2, ivf_nprobe=2, cache_dir=tmp_path
    )
    assert len(rebuilt.doc_ids) == 4


def test_sentence_transformer_encoder_applies_query_prefix_only() -> None:
    captured = []

    class DummyModel:
        def encode(self, texts, **kwargs):
            captured.append(list(texts))
            return np.ones((len(texts), 4), dtype=np.float32)

    spec = DenseModelSpec(
        model_name="BAAI/bge-small-en-v1.5",
        query_prefix="Represent query: ",
        doc_prefix="",
        dim=4,
    )
    enc = SentenceTransformerEncoder(spec)
    enc._model = DummyModel()

    enc.encode(["heart attack"], is_query=True)
    enc.encode(["cardiac abstract"], is_query=False)

    assert captured[0] == ["Represent query: heart attack"]
    assert captured[1] == ["cardiac abstract"]

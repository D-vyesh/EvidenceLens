"""Unit and integration tests for castorini/dhr (DeLADE+[CLS] & Aggretriever)."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest
import torch

from evidencelens.config import AppConfig, DHRModelSpec
from evidencelens.data.scifact_loader import build_documents_from_dict
from evidencelens.pipeline import EvidenceLensEngine
from evidencelens.retrieval.dhr import (
    DHRRetriever,
    LinearPooler,
    _chunked_mlm_max_vocab,
    aggregate_lexical,
    cal_remove_dim,
    densify_lexical,
)


class MockDHREncoder:
    """Offline mock encoder emitting controlled lexical buckets + semantic vectors."""

    def __init__(self, variant: str = "delade") -> None:
        self.spec = DHRModelSpec(
            model_name=f"mock/dhr-{variant}",
            variant=variant,
            lex_dim=4,
            sem_dim=2,
        )

    @property
    def model_name(self) -> str:
        return self.spec.model_name

    @property
    def variant(self) -> str:
        return self.spec.variant

    def _ensure_loaded(self) -> None:
        return None

    def encode_dhr(self, texts, *, is_query: bool = False, show_progress: bool = False):
        lex_vals = []
        lex_idxs = []
        sem_vecs = []
        for text in texts:
            low = text.lower()
            lv = np.zeros(4, dtype=np.float32)
            li = np.zeros(4, dtype=np.int16)
            sv = np.zeros(2, dtype=np.float32)

            if "vitamin d" in low:
                lv[0] = 2.0
                li[0] = 5  # bucket 5
            elif "aspirin" in low:
                # Same lexical coordinate 0 with DIFFERENT bucket index (9) -> GIP must reject!
                lv[0] = 2.0
                li[0] = 9

            if "infarction" in low or "heart attack" in low:
                sv[0] = 1.5
            if "pathology" in low:
                lv[1] = 2.0
                li[1] = 3
                sv[1] = 1.5

            lex_vals.append(lv)
            lex_idxs.append(li)
            sem_vecs.append(sv)

        return (
            np.vstack(lex_vals),
            np.vstack(lex_idxs) if self.variant == "delade" else None,
            np.vstack(sem_vecs),
        )


def test_densify_and_aggregate_lexical_shapes_and_values() -> None:
    assert cal_remove_dim(768, vocab_size=30522) == 570
    assert cal_remove_dim(1280, vocab_size=30522) == -198

    vocab = torch.zeros((2, 30522), dtype=torch.float32)
    vocab[0, 570 + 768 * 2 + 10] = 3.5  # stride bucket 2 at dim 10
    vocab[1, 570 + 768 * 5 + 10] = 1.2  # stride bucket 5 at dim 10

    vals, idxs = densify_lexical(vocab, dims=768)
    assert vals.shape == (2, 768)
    assert idxs.shape == (2, 768)
    assert float(vals[0, 10]) == pytest.approx(3.5)
    assert int(idxs[0, 10]) == 2
    assert int(idxs[1, 10]) == 5

    agg = aggregate_lexical(vocab, dims=640, full=True)
    assert agg.shape == (2, 640)

    with pytest.raises(ValueError):
        densify_lexical(torch.zeros((30522,)), dims=768)


def test_dhr_gip_collision_avoidance_and_cache(tmp_path: Path) -> None:
    corpus = build_documents_from_dict(
        {
            "d_vitd": {
                "title": "Vitamin D study",
                "text": "Vitamin D prevents myocardial infarction.",
            },
            "d_aspirin": {
                "title": "Aspirin study",
                "text": "Aspirin prevents myocardial infarction.",
            },
            "d_path": {
                "title": "Pathology",
                "text": "Digital pathology imaging.",
            },
        }
    )

    enc = MockDHREncoder(variant="delade")
    retriever = DHRRetriever.from_corpus(
        corpus, enc, lamb=1.0, gip_rerank_k=2, cache_dir=tmp_path
    )
    hits = retriever.retrieve("Vitamin D heart attack", top_k=3)
    by_id = {h.doc_id: h for h in hits}

    # d_vitd matches bucket 5 -> lexical_score = 4.0; d_aspirin has bucket 9 != 5 -> lexical_score = 0.0.
    assert hits[0].doc_id == "d_vitd"
    assert by_id["d_vitd"].lexical_score == pytest.approx(4.0)
    assert by_id["d_aspirin"].lexical_score == pytest.approx(0.0)
    assert by_id["d_vitd"].semantic_score == pytest.approx(2.25)

    # Verify brute-force GIP mode (gip_rerank_k=0) and disk cache reload.
    class FailOnDocEncode(MockDHREncoder):
        def encode_dhr(self, texts, *, is_query: bool = False, show_progress: bool = False):
            if not is_query:
                raise AssertionError("Should load DHR representations from cache!")
            return super().encode_dhr(texts, is_query=is_query, show_progress=show_progress)

    reloaded = DHRRetriever.from_corpus(
        corpus, FailOnDocEncode("delade"), lamb=1.0, gip_rerank_k=0, cache_dir=tmp_path
    )
    bf_hits = reloaded.retrieve("Vitamin D heart attack", top_k=2, lamb=0.5)
    assert bf_hits[0].doc_id == "d_vitd"
    assert bf_hits[0].score == pytest.approx(4.0 + 0.5 * 2.25)


def test_engine_supports_dhr_mode_end_to_end() -> None:
    corpus = build_documents_from_dict(
        {
            "101": {
                "title": "Vitamin D trial",
                "text": "Vitamin D lowered myocardial infarction incidence.",
            },
            "102": {
                "title": "Pathology trial",
                "text": "Digital pathology classification.",
            },
        }
    )
    cfg = AppConfig()
    engine = EvidenceLensEngine.from_corpus(
        corpus,
        config=cfg,
        encoder=None,
        build_dense=False,
        dhr_encoder=MockDHREncoder(variant="agg"),
    )
    resp = engine.search("Vitamin D heart attack", mode="dhr", top_k=2)
    assert resp.hits[0].doc_id == "101"
    assert resp.hits[0].dhr_lexical_score == pytest.approx(4.0)
    assert resp.hits[0].dhr_semantic_score == pytest.approx(2.25)
    assert len(resp.hits[0].evidence_sentences) == 1


def test_chunked_mlm_matches_full_vocab_max_and_checkpoint_resume(tmp_path: Path) -> None:
    torch.manual_seed(0)

    class DummyDistilLM(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = type("Cfg", (), {"vocab_size": 16})()
            self.vocab_transform = torch.nn.Linear(8, 8)
            self.activation = torch.nn.GELU()
            self.vocab_layer_norm = torch.nn.LayerNorm(8)
            self.vocab_projector = torch.nn.Linear(8, 16)

    lm = DummyDistilLM()
    tw = LinearPooler(8, 1, tied=True)
    seq_hidden = torch.randn(3, 6, 8)
    mask = torch.tensor(
        [
            [1, 1, 1, 1, 1, 1],
            [1, 1, 1, 0, 0, 0],
            [1, 0, 0, 0, 0, 0],
        ],
        dtype=torch.long,
    )

    with torch.inference_mode():
        h_proj = lm.vocab_layer_norm(lm.activation(lm.vocab_transform(seq_hidden[:, 1:])))
        probs = torch.softmax(lm.vocab_projector(h_proj), dim=-1)
        ref = torch.max((probs * tw(seq_hidden[:, 1:])) * mask[:, 1:].unsqueeze(-1), dim=-2).values
        chk = _chunked_mlm_max_vocab(lm, seq_hidden, mask, tw, is_query=False, token_chunk_size=2)

    assert torch.allclose(ref, chk, atol=1e-6)

    # Verify resumable chunked encoding matches full unchunked encoding for >256 docs.
    texts = [f"Vitamin D trial {i}" for i in range(300)]
    enc = MockDHREncoder(variant="delade")
    lv_full, li_full, sv_full = enc.encode_dhr(texts)
    lv_ckpt, li_ckpt, sv_ckpt = DHRRetriever._encode_with_checkpoint(
        texts, enc, model_cache=tmp_path, fingerprint="fp1", chunk_docs=128
    )
    assert np.allclose(lv_full, lv_ckpt)
    assert np.array_equal(li_full, li_ckpt)
    assert np.allclose(sv_full, sv_ckpt)

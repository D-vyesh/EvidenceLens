"""Headless UI tests for app/streamlit_app.py using Streamlit AppTest."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import streamlit as st
from streamlit.testing.v1 import AppTest

from evidencelens.config import AppConfig, DHRModelSpec
from evidencelens.data.scifact_loader import build_documents_from_dict
from evidencelens.pipeline import EvidenceLensEngine
from evidencelens.retrieval.dense import l2_normalize


class _UiMockDHREncoder:
    spec = DHRModelSpec(model_name="mock/dhr-delade", variant="delade", lex_dim=4, sem_dim=2)
    model_name = "mock/dhr-delade"
    variant = "delade"

    def _ensure_loaded(self) -> None:
        return None

    def encode_dhr(self, texts, *, is_query: bool = False, show_progress: bool = False):
        lv = np.ones((len(texts), 4), dtype=np.float32)
        li = np.zeros((len(texts), 4), dtype=np.int16)
        sv = np.ones((len(texts), 2), dtype=np.float32)
        return lv, li, sv


class _UiMockEncoder:
    model_name = "BAAI/bge-small-en-v1.5"
    dim = 3

    def encode(self, texts, *, is_query: bool = False, show_progress: bool = False):
        rows = []
        for t in texts:
            low = t.lower()
            v = np.array([0.05, 0.05, 0.05], dtype=np.float32)
            if any(w in low for w in ("heart attack", "myocardial infarction", "vitamin d")):
                v[0] += 1.0
            if any(w in low for w in ("one-child", "population growth", "rural china")):
                v[1] += 1.0
            if "aspirin" in low:
                v[2] += 1.0
            rows.append(v)
        return l2_normalize(np.vstack(rows))


def _mock_engine() -> EvidenceLensEngine:
    corpus = build_documents_from_dict(
        {
            "101": {
                "title": "Vitamin D and cardiovascular outcomes",
                "text": (
                    "We enrolled elderly participants. "
                    "High dose vitamin D reduced myocardial infarction incidence (p < 0.05)."
                ),
            },
            "102": {
                "title": "Perinatal mortality in rural China: retrospective cohort study.",
                "text": "The one-child policy lowered population growth across rural provinces.",
            },
            "103": {
                "title": "Aspirin in diabetic vascular events",
                "text": "Daily aspirin reduced serious vascular events by 12%.",
            },
        }
    )
    cfg = AppConfig()
    cfg.rrf.fusion_depth = 10
    return EvidenceLensEngine.from_corpus(
        corpus,
        config=cfg,
        encoder=_UiMockEncoder(),
        dhr_encoder=_UiMockDHREncoder(),
    )


def test_streamlit_app_renders_search_and_benchmark_tabs(monkeypatch) -> None:
    st.cache_resource.clear()
    app_path = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"
    at = AppTest.from_file(str(app_path), default_timeout=30)

    # Patch load_engine inside the executed app script context via sys.modules after initial import,
    # or patch EvidenceLensEngine.from_config so cached load_engine returns our fast mock engine.
    monkeypatch.setattr(
        EvidenceLensEngine, "from_config", classmethod(lambda cls, *a, **kw: _mock_engine())
    )
    at.run()

    assert not at.exception
    assert not at.error
    assert len(at.title) >= 1 and "EvidenceLens" in at.title[0].value
    assert len(at.tabs) == 2

    # Verify default search rendered ranked card HTML and metrics cleanly.
    markdown_text = "\n".join(m.value for m in at.markdown)
    assert "Vitamin D and cardiovascular outcomes" in markdown_text
    assert "Candidate Evidence Sentence" in markdown_text

    # Switch sidebar mode to DHR (castorini/dhr) and verify DHR lexical/semantic pills render.
    at.sidebar.radio[0].set_value("DHR (castorini/dhr · 10.1145/3582426)").run()
    assert not at.exception
    assert not at.error
    dhr_markdown = "\n".join(m.value for m in at.markdown)
    assert "DHR Lexical:" in dhr_markdown
    assert "DHR Semantic [CLS]:" in dhr_markdown

    # Switch sidebar mode to BM25 and re-run cleanly.
    at.sidebar.radio[0].set_value("BM25 (Sparse Lexical)").run()
    assert not at.exception
    assert not at.error

    # Click preset button #1 ("The one-child policy...") and verify results update cleanly.
    at.button[1].click().run()
    assert not at.exception
    markdown_after_preset = "\n".join(m.value for m in at.markdown)
    assert "Perinatal mortality in rural China" in markdown_after_preset

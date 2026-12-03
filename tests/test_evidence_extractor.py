"""Tests for Stage 2 evidence sentence extraction and safe HTML highlighting."""

from __future__ import annotations

import numpy as np

from evidencelens.evidence.extractor import EvidenceExtractor, highlight_sentence_html
from evidencelens.retrieval.dense import l2_normalize


class SentenceMockEncoder:
    model_name = "mock/sent-encoder"
    dim = 3

    def encode(self, texts, *, is_query: bool = False, show_progress: bool = False):
        rows = []
        for t in texts:
            low = t.lower()
            v = np.array([0.05, 0.05, 0.05], dtype=np.float32)
            if any(w in low for w in ("heart attack", "myocardial infarction", "vascular")):
                v[0] += 1.0
            if "aspirin" in low:
                v[1] += 1.0
            if "bleeding" in low:
                v[2] += 1.0
            rows.append(v)
        return l2_normalize(np.vstack(rows))


def test_evidence_extractor_hybrid_and_lexical_modes() -> None:
    sentences = [
        "Background: patients were enrolled across twelve clinics.",
        "Aspirin lowered myocardial infarction and vascular mortality by 12% (p < 0.05).",
        "Minor gastrointestinal bleeding was recorded in placebo controls.",
    ]
    claim = "Aspirin prevents heart attack"

    hybrid_extractor = EvidenceExtractor(encoder=SentenceMockEncoder(), alpha=0.7)
    top_hybrid = hybrid_extractor.extract(claim, sentences, top_n=1)
    assert len(top_hybrid) == 1
    assert top_hybrid[0].index == 1
    assert "&lt; 0.05" in top_hybrid[0].highlighted_html
    assert '<mark class="ev-mark">Aspirin</mark>' in top_hybrid[0].highlighted_html

    # Pure lexical fallback when encoder=None.
    lex_extractor = EvidenceExtractor(encoder=None, alpha=0.7)
    top_lex = lex_extractor.extract("Aspirin prevents bleeding", sentences, top_n=1)
    assert top_lex[0].index in {1, 2}


def test_highlight_sentence_html_escapes_tags() -> None:
    raw = "Results showed p < 0.01 & <script>alert(1)</script> for Vitamin D."
    highlighted = highlight_sentence_html(raw, "Vitamin D results")
    assert "<script>" not in highlighted
    assert "&lt;script&gt;" in highlighted
    assert '<mark class="ev-mark">Vitamin</mark>' in highlighted

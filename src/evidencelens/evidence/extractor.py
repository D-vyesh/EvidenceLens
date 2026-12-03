"""Hybrid Stage 2 candidate evidence sentence scoring and safe HTML highlighting."""

from __future__ import annotations

import html
import re
from typing import Mapping, Sequence

import numpy as np

from evidencelens.data.scifact_loader import SciFactDocument
from evidencelens.retrieval.base import EvidenceSentence
from evidencelens.retrieval.dense import TextEncoder
from evidencelens.retrieval.preprocessing import tokenize


def highlight_sentence_html(sentence: str, claim: str) -> str:
    """
    Escape raw HTML in sentence and highlight matched claim keywords in <mark> tags.
    Escaping first prevents biomedical inequality symbols (e.g. 'p < 0.05') from breaking HTML.
    """
    escaped_sentence = html.escape(sentence, quote=False)
    claim_tokens = tokenize(claim, remove_stopwords=True, keep_negations=True)
    if not claim_tokens:
        claim_tokens = tokenize(claim, remove_stopwords=False, keep_negations=True)
    if not claim_tokens:
        return escaped_sentence

    unique_tokens = sorted(set(claim_tokens), key=len, reverse=True)
    pattern = re.compile(
        r"\b(" + "|".join(re.escape(tok) for tok in unique_tokens) + r")\b",
        flags=re.IGNORECASE,
    )
    return pattern.sub(r'<mark class="ev-mark">\1</mark>', escaped_sentence)


def _lexical_overlap_score(sentence: str, claim_token_set: set[str]) -> float:
    if not claim_token_set:
        return 0.0
    sent_tokens = set(tokenize(sentence, remove_stopwords=True, keep_negations=True))
    if not sent_tokens:
        return 0.0
    return len(sent_tokens & claim_token_set) / len(claim_token_set)


class EvidenceExtractor:
    """Score and rank candidate sentences within top-ranked abstracts."""

    def __init__(self, encoder: TextEncoder | None = None, alpha: float = 0.7) -> None:
        if not 0.0 <= alpha <= 1.0:
            raise ValueError(f"Evidence alpha must be within [0, 1], got {alpha}")
        self.encoder = encoder
        self.alpha = alpha

    def extract_for_documents(
        self,
        claim: str,
        docs: Sequence[SciFactDocument],
        *,
        alpha: float | None = None,
        top_n: int = 1,
    ) -> dict[str, list[EvidenceSentence]]:
        """Score sentences across multiple retrieved documents using a single batched encode."""
        if top_n <= 0 or not docs:
            return {doc.doc_id: [] for doc in docs}

        eff_alpha = self.alpha if alpha is None else alpha
        if not 0.0 <= eff_alpha <= 1.0:
            raise ValueError(f"Evidence alpha must be within [0, 1], got {eff_alpha}")

        use_semantic = self.encoder is not None and eff_alpha > 0.0 and bool(claim.strip())
        if not use_semantic:
            eff_alpha = 0.0

        flat_entries: list[tuple[str, int, str]] = []
        for doc in docs:
            sentences = doc.sentences if doc.sentences else ((doc.text,) if doc.text else ())
            for idx, sent in enumerate(sentences):
                if sent.strip():
                    flat_entries.append((doc.doc_id, idx, sent))

        if not flat_entries:
            return {doc.doc_id: [] for doc in docs}

        semantic_scores = np.zeros(len(flat_entries), dtype=np.float32)
        if use_semantic and self.encoder is not None:
            q_vec = self.encoder.encode([claim], is_query=True)[0]
            sent_texts = [entry[2] for entry in flat_entries]
            s_vecs = self.encoder.encode(sent_texts, is_query=False)
            dots = s_vecs @ q_vec
            semantic_scores = np.clip(dots, 0.0, 1.0)

        claim_tokens = set(tokenize(claim, remove_stopwords=True, keep_negations=True))
        if not claim_tokens:
            claim_tokens = set(tokenize(claim, remove_stopwords=False, keep_negations=True))

        grouped: dict[str, list[EvidenceSentence]] = {doc.doc_id: [] for doc in docs}
        for pos, (doc_id, sent_idx, sent_text) in enumerate(flat_entries):
            sem_score = float(semantic_scores[pos])
            lex_score = _lexical_overlap_score(sent_text, claim_tokens)
            combined = eff_alpha * sem_score + (1.0 - eff_alpha) * lex_score
            grouped[doc_id].append(
                EvidenceSentence(
                    index=sent_idx,
                    text=sent_text,
                    score=float(combined),
                    semantic_score=sem_score,
                    lexical_score=lex_score,
                    highlighted_html=highlight_sentence_html(sent_text, claim),
                )
            )

        ranked_by_doc: dict[str, list[EvidenceSentence]] = {}
        for doc in docs:
            candidates = grouped[doc.doc_id]
            candidates.sort(
                key=lambda s: (-s.score, -s.semantic_score, -s.lexical_score, s.index)
            )
            ranked_by_doc[doc.doc_id] = candidates[:top_n]
        return ranked_by_doc

    def extract(
        self,
        claim: str,
        sentences: Sequence[str],
        *,
        alpha: float | None = None,
        top_n: int = 1,
    ) -> list[EvidenceSentence]:
        """Score sentences for a single abstract."""
        doc = SciFactDocument(
            doc_id="_single",
            title="",
            text=" ".join(sentences),
            full_text=" ".join(sentences),
            sentences=tuple(sentences),
        )
        return self.extract_for_documents(claim, [doc], alpha=alpha, top_n=top_n)["_single"]

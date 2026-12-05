"""Unified two-stage EvidenceLens search engine."""

from __future__ import annotations

from pathlib import Path
import time
from typing import Literal, Mapping

from evidencelens.config import AppConfig, load_config, resolve_path
from evidencelens.data.scifact_loader import (
    SciFactDocument,
    ensure_scifact_downloaded,
    load_scifact_corpus,
)
from evidencelens.evidence.extractor import EvidenceExtractor
from evidencelens.retrieval.base import HybridCandidate, SearchHit, SearchResponse
from evidencelens.retrieval.bm25 import BM25Retriever
from evidencelens.retrieval.dense import (
    DenseRetriever,
    SentenceTransformerEncoder,
    TextEncoder,
)
from evidencelens.retrieval.dhr import DHREncoder, DHRRetriever, DHRScoredDoc
from evidencelens.retrieval.rrf import reciprocal_rank_fusion

RetrievalMode = Literal["hybrid", "dhr", "bm25", "dense"]


class EvidenceLensEngine:
    """Two-stage hybrid retrieval and candidate evidence extraction engine."""

    def __init__(
        self,
        corpus: Mapping[str, SciFactDocument],
        bm25_retriever: BM25Retriever,
        dense_retriever: DenseRetriever | None,
        evidence_extractor: EvidenceExtractor,
        config: AppConfig | None = None,
        dhr_retriever: DHRRetriever | None = None,
    ) -> None:
        self.corpus = dict(corpus)
        self.bm25 = bm25_retriever
        self.dense = dense_retriever
        self.dhr = dhr_retriever
        self.extractor = evidence_extractor
        self.config = config or AppConfig()

    @classmethod
    def from_corpus(
        cls,
        corpus: Mapping[str, SciFactDocument],
        *,
        config: AppConfig | None = None,
        encoder: TextEncoder | None = None,
        cache_dir: str | Path | None = None,
        build_dense: bool = True,
        dhr_encoder: DHREncoder | None = None,
        dhr_cache_dir: str | Path | None = None,
        build_dhr: bool = False,
        show_progress: bool = False,
    ) -> EvidenceLensEngine:
        """Assemble an engine directly from an in-memory corpus dictionary."""
        cfg = config or AppConfig()
        bm25 = BM25Retriever(
            corpus,
            k1=cfg.bm25.k1,
            b=cfg.bm25.b,
            remove_stopwords=cfg.bm25.remove_stopwords,
            keep_negations=cfg.bm25.keep_negations,
        )

        dense_retriever: DenseRetriever | None = None
        active_encoder = encoder
        if build_dense:
            if active_encoder is None:
                active_encoder = SentenceTransformerEncoder(
                    cfg.dense.active_model, batch_size=cfg.dense.batch_size
                )
            dense_retriever = DenseRetriever.from_corpus(
                corpus,
                active_encoder,
                index_type=cfg.dense.index_type,
                ivf_nlist=cfg.dense.ivf_nlist,
                ivf_nprobe=cfg.dense.ivf_nprobe,
                cache_dir=cache_dir,
                show_progress=show_progress,
            )

        dhr_retriever: DHRRetriever | None = None
        if build_dhr or dhr_encoder is not None:
            active_dhr_encoder = dhr_encoder or DHREncoder(
                cfg.dhr.active_model, batch_size=cfg.dhr.batch_size
            )
            dhr_retriever = DHRRetriever.from_corpus(
                corpus,
                active_dhr_encoder,
                lamb=cfg.dhr.lamb,
                gip_rerank_k=cfg.dhr.gip_rerank_k,
                cache_dir=dhr_cache_dir,
                show_progress=show_progress,
            )

        extractor = EvidenceExtractor(encoder=active_encoder, alpha=cfg.evidence.alpha)
        return cls(
            corpus=corpus,
            bm25_retriever=bm25,
            dense_retriever=dense_retriever,
            evidence_extractor=extractor,
            config=cfg,
            dhr_retriever=dhr_retriever,
        )

    def warmup(self, *, include_dhr: bool = True) -> None:
        """Pre-load lazy encoder weights so the first interactive query runs at warm latency."""
        if self.dense is not None:
            self.dense.encoder.encode(["warmup"], is_query=True)
        if include_dhr and self.dhr is not None:
            self.dhr.encoder._ensure_loaded()

    @classmethod
    def from_config(
        cls,
        config_path: str | Path | None = None,
        *,
        encoder: TextEncoder | None = None,
        dhr_encoder: DHREncoder | None = None,
        show_progress: bool = False,
    ) -> EvidenceLensEngine:
        """Load SciFact corpus and cached/built indexes from configuration."""
        cfg = load_config(config_path)
        data_dir = resolve_path(cfg.dataset.data_dir)
        dataset_dir = ensure_scifact_downloaded(data_dir=data_dir, url=cfg.dataset.url)
        corpus = load_scifact_corpus(dataset_dir)
        artifacts_dir = resolve_path(cfg.dense.artifacts_dir)
        dhr_artifacts_dir = resolve_path(cfg.dhr.artifacts_dir)
        return cls.from_corpus(
            corpus,
            config=cfg,
            encoder=encoder,
            cache_dir=artifacts_dir,
            build_dense=True,
            dhr_encoder=dhr_encoder,
            dhr_cache_dir=dhr_artifacts_dir,
            build_dhr=cfg.dhr.enabled,
            show_progress=show_progress,
        )

    def search(
        self,
        claim: str,
        *,
        mode: RetrievalMode = "hybrid",
        top_k: int = 5,
        rrf_k: int | None = None,
        w_bm25: float | None = None,
        w_dense: float | None = None,
        fusion_depth: int | None = None,
        dhr_lamb: float | None = None,
        evidence_alpha: float | None = None,
        top_sentences: int | None = None,
        extract_evidence: bool = True,
    ) -> SearchResponse:
        """Run Stage 1 retrieval and Stage 2 sentence-level evidence extraction."""
        if mode not in {"hybrid", "dhr", "bm25", "dense"}:
            raise ValueError(f"Invalid retrieval mode: {mode}")
        if not claim.strip() or top_k <= 0:
            return SearchResponse(
                claim=claim, mode=mode, hits=[], retrieval_ms=0.0, evidence_ms=0.0, total_ms=0.0
            )
        if mode in {"hybrid", "dense"} and self.dense is None:
            raise RuntimeError(f"Mode '{mode}' requires a dense retriever, but none is loaded.")
        if mode == "dhr" and self.dhr is None:
            raise RuntimeError("Mode 'dhr' requires a DHR retriever, but none is loaded.")

        t_start = time.perf_counter()
        eff_rrf_k = self.config.rrf.k if rrf_k is None else rrf_k
        eff_w_bm25 = self.config.rrf.w_bm25 if w_bm25 is None else w_bm25
        eff_w_dense = self.config.rrf.w_dense if w_dense is None else w_dense
        eff_depth = max(top_k, self.config.rrf.fusion_depth if fusion_depth is None else fusion_depth)

        dhr_hits_map: dict[str, DHRScoredDoc] = {}
        if mode == "dhr":
            assert self.dhr is not None
            dhr_hits = self.dhr.retrieve(claim, top_k=top_k, lamb=dhr_lamb)
            dhr_hits_map = {h.doc_id: h for h in dhr_hits}
            candidates = [
                HybridCandidate(doc_id=h.doc_id, rrf_score=h.score, rank=h.rank)
                for h in dhr_hits
            ]
        else:
            candidates = self._stage1_retrieve(
                claim=claim,
                mode=mode,
                top_k=top_k,
                depth=eff_depth,
                rrf_k=eff_rrf_k,
                w_bm25=eff_w_bm25,
                w_dense=eff_w_dense,
            )
        t_retrieval = time.perf_counter()

        docs = [self.corpus[c.doc_id] for c in candidates if c.doc_id in self.corpus]
        evidence_map = (
            self.extractor.extract_for_documents(
                claim,
                docs,
                alpha=evidence_alpha,
                top_n=self.config.evidence.top_sentences if top_sentences is None else top_sentences,
            )
            if extract_evidence
            else {}
        )
        t_end = time.perf_counter()

        hits: list[SearchHit] = []
        for cand in candidates:
            doc = self.corpus.get(cand.doc_id)
            if doc is None:
                continue
            dhr_info = dhr_hits_map.get(doc.doc_id)
            if mode in {"hybrid", "dhr"}:
                primary_score = cand.rrf_score
            elif mode == "bm25":
                primary_score = cand.bm25_score
            else:
                primary_score = cand.dense_score

            hits.append(
                SearchHit(
                    rank=cand.rank,
                    doc_id=doc.doc_id,
                    title=doc.title,
                    abstract=doc.text,
                    score=float(primary_score or 0.0),
                    mode=mode,
                    bm25_rank=cand.bm25_rank,
                    bm25_score=cand.bm25_score,
                    dense_rank=cand.dense_rank,
                    dense_score=cand.dense_score,
                    rrf_score=cand.rrf_score if mode == "hybrid" else None,
                    dhr_lexical_score=dhr_info.lexical_score if dhr_info else None,
                    dhr_semantic_score=dhr_info.semantic_score if dhr_info else None,
                    evidence_sentences=evidence_map.get(doc.doc_id, []),
                    all_sentences=list(doc.sentences),
                )
            )

        retrieval_ms = (t_retrieval - t_start) * 1000.0
        evidence_ms = (t_end - t_retrieval) * 1000.0
        total_ms = (t_end - t_start) * 1000.0
        return SearchResponse(
            claim=claim,
            mode=mode,
            hits=hits,
            retrieval_ms=round(retrieval_ms, 2),
            evidence_ms=round(evidence_ms, 2),
            total_ms=round(total_ms, 2),
        )

    def _stage1_retrieve(
        self,
        *,
        claim: str,
        mode: RetrievalMode,
        top_k: int,
        depth: int,
        rrf_k: int,
        w_bm25: float,
        w_dense: float,
    ) -> list[HybridCandidate]:
        if mode == "bm25":
            bm25_hits = self.bm25.retrieve(claim, top_k=top_k)
            return [
                HybridCandidate(
                    doc_id=h.doc_id,
                    rrf_score=0.0,
                    rank=h.rank,
                    bm25_rank=h.rank,
                    bm25_score=h.score,
                )
                for h in bm25_hits
            ]

        if mode == "dense":
            assert self.dense is not None
            dense_hits = self.dense.retrieve(claim, top_k=top_k)
            return [
                HybridCandidate(
                    doc_id=h.doc_id,
                    rrf_score=0.0,
                    rank=h.rank,
                    dense_rank=h.rank,
                    dense_score=h.score,
                )
                for h in dense_hits
            ]

        assert self.dense is not None
        bm25_list = self.bm25.retrieve(claim, top_k=depth)
        dense_list = self.dense.retrieve(claim, top_k=depth)
        return reciprocal_rank_fusion(
            ranked_lists={"bm25": bm25_list, "dense": dense_list},
            weights={"bm25": w_bm25, "dense": w_dense},
            k=rrf_k,
            top_k=top_k,
        )

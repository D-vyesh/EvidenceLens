"""Dense semantic retrieval powered by SentenceTransformers and FAISS."""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import Mapping, Protocol, Sequence

import faiss
import numpy as np

from evidencelens.config import DenseModelSpec
from evidencelens.data.scifact_loader import SciFactDocument
from evidencelens.retrieval.base import ScoredDoc

logger = logging.getLogger(__name__)


class TextEncoder(Protocol):
    """Protocol for dense text encoders returning L2-normalized float32 embeddings."""

    @property
    def model_name(self) -> str:
        ...

    @property
    def dim(self) -> int:
        ...

    def encode(
        self,
        texts: Sequence[str],
        *,
        is_query: bool = False,
        show_progress: bool = False,
    ) -> np.ndarray:
        """Encode texts into shape (N, D) float32 L2-normalized vectors."""
        ...


def l2_normalize(vectors: np.ndarray) -> np.ndarray:
    """Safely L2-normalize a 2D float32 array without dividing by zero."""
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[np.newaxis, :]
    if arr.size == 0:
        return arr
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    safe_norms = np.where(norms > 1e-12, norms, 1.0)
    return (arr / safe_norms).astype(np.float32)


def compute_corpus_fingerprint(
    doc_ids: Sequence[str],
    texts: Sequence[str],
    model_name: str,
    doc_prefix: str,
) -> str:
    """Compute a deterministic hash so cached FAISS artifacts invalidate on any change."""
    hasher = hashlib.sha256()
    hasher.update(f"{model_name}|{doc_prefix}|{len(doc_ids)}".encode("utf-8"))
    for doc_id, text in zip(doc_ids, texts):
        hasher.update(doc_id.encode("utf-8"))
        hasher.update(b"\x00")
        hasher.update(text.encode("utf-8"))
        hasher.update(b"\n")
    return hasher.hexdigest()


def model_slug(model_name: str) -> str:
    """Convert a HuggingFace model identifier into a filesystem-safe directory name."""
    return model_name.replace("/", "__").replace(":", "_")


class SentenceTransformerEncoder:
    """Lazy-loading SentenceTransformer bi-encoder with query/doc prefix support."""

    def __init__(self, spec: DenseModelSpec, batch_size: int = 32) -> None:
        self.spec = spec
        self.batch_size = batch_size
        self._model = None

    @property
    def model_name(self) -> str:
        return self.spec.model_name

    @property
    def dim(self) -> int:
        return self.spec.dim

    def _get_model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.spec.model_name)
        return self._model

    def encode(
        self,
        texts: Sequence[str],
        *,
        is_query: bool = False,
        show_progress: bool = False,
    ) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.spec.dim), dtype=np.float32)

        prefix = self.spec.query_prefix if is_query else self.spec.doc_prefix
        prepared = [f"{prefix}{t}" if prefix else t for t in texts]
        model = self._get_model()
        embeddings = model.encode(
            prepared,
            batch_size=self.batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=show_progress,
        )
        return l2_normalize(embeddings)


def _build_faiss_index(
    embeddings: np.ndarray,
    index_type: str = "flat",
    ivf_nlist: int = 64,
    ivf_nprobe: int = 8,
) -> faiss.Index:
    """Build an inner-product FAISS index (exact FlatIP or approximate IVFFlat)."""
    dim = int(embeddings.shape[1])
    n_docs = int(embeddings.shape[0])

    if index_type == "ivf" and n_docs >= max(ivf_nlist, 1):
        quantizer = faiss.IndexFlatIP(dim)
        index = faiss.IndexIVFFlat(quantizer, dim, ivf_nlist, faiss.METRIC_INNER_PRODUCT)
        index.train(embeddings)
        index.add(embeddings)
        index.nprobe = min(ivf_nprobe, ivf_nlist)
        return index

    if index_type == "ivf":
        logger.warning(
            "Corpus size (%d) < ivf_nlist (%d); falling back to IndexFlatIP.",
            n_docs,
            ivf_nlist,
        )

    index = faiss.IndexFlatIP(dim)
    if n_docs > 0:
        index.add(embeddings)
    return index


class DenseRetriever:
    """FAISS-backed dense vector retriever for scientific abstracts."""

    def __init__(
        self,
        encoder: TextEncoder,
        doc_ids: list[str],
        embeddings: np.ndarray,
        index: faiss.Index,
        fingerprint: str,
        index_type: str = "flat",
    ) -> None:
        self.encoder = encoder
        self.doc_ids = doc_ids
        self.embeddings = embeddings
        self.index = index
        self.fingerprint = fingerprint
        self.index_type = index_type

    @classmethod
    def from_corpus(
        cls,
        corpus: Mapping[str, SciFactDocument],
        encoder: TextEncoder,
        *,
        index_type: str = "flat",
        ivf_nlist: int = 64,
        ivf_nprobe: int = 8,
        cache_dir: str | Path | None = None,
        show_progress: bool = False,
    ) -> DenseRetriever:
        """Build a dense index from corpus or load a matching cached FAISS index."""
        doc_ids = list(corpus.keys())
        texts = [corpus[doc_id].full_text for doc_id in doc_ids]
        doc_prefix = getattr(getattr(encoder, "spec", None), "doc_prefix", "")
        fingerprint = compute_corpus_fingerprint(
            doc_ids, texts, encoder.model_name, doc_prefix
        )

        if cache_dir is not None:
            model_cache = Path(cache_dir) / model_slug(encoder.model_name)
            loaded = cls._try_load_cache(
                model_cache, encoder, fingerprint, index_type=index_type, ivf_nprobe=ivf_nprobe
            )
            if loaded is not None:
                return loaded

        embeddings = encoder.encode(texts, is_query=False, show_progress=show_progress)
        index = _build_faiss_index(
            embeddings,
            index_type=index_type,
            ivf_nlist=ivf_nlist,
            ivf_nprobe=ivf_nprobe,
        )
        retriever = cls(
            encoder=encoder,
            doc_ids=doc_ids,
            embeddings=embeddings,
            index=index,
            fingerprint=fingerprint,
            index_type=index_type,
        )

        if cache_dir is not None:
            retriever.save(Path(cache_dir) / model_slug(encoder.model_name))
        return retriever

    @classmethod
    def _try_load_cache(
        cls,
        model_cache: Path,
        encoder: TextEncoder,
        expected_fingerprint: str,
        *,
        index_type: str,
        ivf_nprobe: int,
    ) -> DenseRetriever | None:
        manifest_path = model_cache / "manifest.json"
        emb_path = model_cache / "embeddings.npy"
        ids_path = model_cache / "doc_ids.json"
        idx_path = model_cache / "faiss.index"
        if not (
            manifest_path.exists()
            and emb_path.exists()
            and ids_path.exists()
            and idx_path.exists()
        ):
            return None

        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if (
                manifest.get("fingerprint") != expected_fingerprint
                or manifest.get("index_type") != index_type
            ):
                return None

            doc_ids = json.loads(ids_path.read_text(encoding="utf-8"))
            embeddings = np.load(emb_path).astype(np.float32)
            index = faiss.read_index(str(idx_path))
            if hasattr(index, "nprobe"):
                index.nprobe = ivf_nprobe
            return cls(
                encoder=encoder,
                doc_ids=doc_ids,
                embeddings=embeddings,
                index=index,
                fingerprint=expected_fingerprint,
                index_type=index_type,
            )
        except Exception as exc:
            logger.warning("Ignoring invalid FAISS cache at %s: %s", model_cache, exc)
            return None

    def save(self, model_cache: str | Path) -> Path:
        """Persist embeddings, doc IDs, FAISS index, and manifest to disk."""
        target = Path(model_cache)
        target.mkdir(parents=True, exist_ok=True)
        np.save(target / "embeddings.npy", self.embeddings)
        (target / "doc_ids.json").write_text(
            json.dumps(self.doc_ids), encoding="utf-8"
        )
        faiss.write_index(self.index, str(target / "faiss.index"))
        manifest = {
            "model_name": self.encoder.model_name,
            "fingerprint": self.fingerprint,
            "index_type": self.index_type,
            "num_docs": len(self.doc_ids),
            "dim": int(self.embeddings.shape[1]) if self.embeddings.size else self.encoder.dim,
        }
        (target / "manifest.json").write_text(
            json.dumps(manifest, indent=2), encoding="utf-8"
        )
        return target

    def retrieve(self, query: str, top_k: int = 10) -> list[ScoredDoc]:
        """Return top-k documents by cosine similarity."""
        if not query.strip() or top_k <= 0 or not self.doc_ids:
            return []
        return self.retrieve_batch({"q": query}, top_k=top_k)["q"]

    def retrieve_batch(
        self,
        queries: Mapping[str, str],
        top_k: int = 100,
        show_progress: bool = False,
    ) -> dict[str, list[ScoredDoc]]:
        """Batch-encode queries and execute vectorized FAISS similarity search."""
        if not queries or top_k <= 0 or not self.doc_ids:
            return {qid: [] for qid in queries}

        qids = list(queries.keys())
        q_texts = [queries[qid] for qid in qids]
        q_vecs = self.encoder.encode(q_texts, is_query=True, show_progress=show_progress)

        effective_k = min(top_k, len(self.doc_ids))
        scores_mat, indices_mat = self.index.search(q_vecs, effective_k)

        results: dict[str, list[ScoredDoc]] = {}
        for row_idx, qid in enumerate(qids):
            hits: list[ScoredDoc] = []
            for rank, (doc_idx, score) in enumerate(
                zip(indices_mat[row_idx], scores_mat[row_idx]), start=1
            ):
                if doc_idx < 0 or doc_idx >= len(self.doc_ids):
                    continue
                hits.append(
                    ScoredDoc(
                        doc_id=self.doc_ids[int(doc_idx)],
                        score=float(score),
                        rank=rank,
                    )
                )
            results[qid] = hits
        return results

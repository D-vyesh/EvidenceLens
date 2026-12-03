"""Dense Hybrid Representations (DHR) from Lin & Lin (ACM TOIS 2023, DOI: 10.1145/3582426).

Implements inference for pretrained castorini/dhr checkpoints:
  - DeLADE+[CLS] (e.g. jacklin/DeLADE-CLS-P, jacklin/DeLADE-CLS):
      Densified lexical representation (strided max-pooling + GIP index/value matching)
      combined with a [CLS] semantic projection.
  - Aggretriever (e.g. jacklin/DistilBERT-AGG):
      Aggregated signed lexical representation concatenated with [CLS] semantic
      projection into a single dense vector compatible with standard FAISS IndexFlatIP.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import logging
from pathlib import Path
from typing import Literal, Mapping, Sequence

import faiss
import numpy as np
import torch
import torch.nn as nn

from evidencelens.config import DHRModelSpec
from evidencelens.data.scifact_loader import SciFactDocument
from evidencelens.retrieval.base import ScoredDoc
from evidencelens.retrieval.dense import compute_corpus_fingerprint, model_slug

logger = logging.getLogger(__name__)

DHRVariant = Literal["delade", "agg"]


@dataclass(frozen=True)
class DHRScoredDoc(ScoredDoc):
    """DHR ranking entry decomposing single-model score into lexical and semantic parts."""

    lexical_score: float = 0.0
    semantic_score: float = 0.0


def cal_remove_dim(dims: int, vocab_size: int = 30522) -> int:
    """Compute prefix tokens to skip/pad before strided lexical densification (castorini/dhr)."""
    remove_dims = vocab_size % dims
    if remove_dims > 1000:
        remove_dims -= dims
    return remove_dims


def densify_lexical(
    lexical_reps: torch.Tensor,
    dims: int = 768,
    remove_dims: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Densify high-dimensional lexical logits into (value_reps, bucket_indices) via strided max."""
    if lexical_reps.ndim != 2:
        raise ValueError(
            f"Expected 2D lexical tensor (batch, vocab), got shape {tuple(lexical_reps.shape)}"
        )

    vocab_size = lexical_reps.shape[-1]
    eff_remove = cal_remove_dim(dims, vocab_size) if remove_dims is None else remove_dims
    if eff_remove < 0 or (vocab_size - eff_remove) % dims != 0:
        raise ValueError(
            f"Cannot densify vocab={vocab_size} into dims={dims} with remove_dims={eff_remove}"
        )

    batch_size = lexical_reps.shape[0]
    sliced = lexical_reps[:, eff_remove:].view(batch_size, -1, dims)
    value_reps, index_reps = sliced.max(dim=1)
    return value_reps, index_reps


def aggregate_lexical(
    lexical_reps: torch.Tensor,
    dims: int = 640,
    full: bool = True,
) -> torch.Tensor:
    """Aggregate vocabulary logits into a compact signed dense vector (Aggretriever)."""
    if lexical_reps.ndim != 2:
        raise ValueError(
            f"Expected 2D lexical tensor (batch, vocab), got shape {tuple(lexical_reps.shape)}"
        )

    vocab_size = lexical_reps.shape[-1]
    batch_size = lexical_reps.shape[0]
    if full:
        remove_dims = cal_remove_dim(dims * 2, vocab_size)
        if remove_dims >= 0:
            reshaped = lexical_reps[:, remove_dims:].view(batch_size, -1, dims * 2)
        else:
            padded = torch.nn.functional.pad(lexical_reps, (0, -remove_dims), "constant", 0.0)
            reshaped = padded.view(batch_size, -1, dims * 2)

        tok_reps, _ = reshaped.max(dim=1)
        pos_reps = tok_reps[:, 0 : 2 * dims : 2]
        neg_reps = tok_reps[:, 1 : 2 * dims : 2]
        pos_mask = pos_reps > neg_reps
        return torch.where(pos_mask, pos_reps, -neg_reps)

    remove_dims = cal_remove_dim(dims, vocab_size)
    if remove_dims >= 0:
        reshaped = lexical_reps[:, remove_dims:].view(batch_size, -1, dims)
    else:
        padded = torch.nn.functional.pad(lexical_reps, (0, -remove_dims), "constant", 0.0)
        reshaped = padded.view(batch_size, -1, dims)
    tok_reps, _ = reshaped.max(dim=1)
    return tok_reps


class LinearPooler(nn.Module):
    """Projection head matching castorini/dhr LinearPooler state dict layout."""

    def __init__(self, input_dim: int = 768, output_dim: int = 128, tied: bool = True) -> None:
        super().__init__()
        self.linear_q = nn.Linear(input_dim, output_dim)
        self.linear_p = self.linear_q if tied else nn.Linear(input_dim, output_dim)

    def forward(self, x: torch.Tensor, is_query: bool = True) -> torch.Tensor:
        return self.linear_q(x) if is_query else self.linear_p(x)


def _load_pooler_from_hub_or_dir(
    model_name_or_path: str,
    prefix: str,
    default_out_dim: int,
) -> LinearPooler | None:
    """Load pooler.pt / TermWeightTrans.pt from local folder or HuggingFace Hub."""
    local_dir = Path(model_name_or_path)
    if local_dir.is_dir():
        cfg_file = local_dir / f"{prefix}_config.json"
        pt_file = local_dir / f"{prefix}.pt"
        if not (cfg_file.exists() and pt_file.exists()):
            return None
        cfg_path, pt_path = str(cfg_file), str(pt_file)
    else:
        from huggingface_hub import hf_hub_download

        try:
            cfg_path = hf_hub_download(model_name_or_path, f"{prefix}_config.json")
            pt_path = hf_hub_download(model_name_or_path, f"{prefix}.pt")
        except Exception:
            return None

    cfg_dict = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
    pooler = LinearPooler(
        input_dim=int(cfg_dict.get("input_dim", 768)),
        output_dim=int(cfg_dict.get("output_dim", default_out_dim)),
        tied=bool(cfg_dict.get("tied", True)),
    )
    state = torch.load(pt_path, map_location="cpu", weights_only=True)
    pooler.load_state_dict(state)
    pooler.eval()
    return pooler


def _chunked_mlm_max_vocab(
    lm: nn.Module,
    seq_hidden: torch.Tensor,
    attention_mask: torch.Tensor,
    term_weight_trans: nn.Module | None,
    *,
    is_query: bool,
    token_chunk_size: int = 512,
) -> torch.Tensor:
    """Compute max-pooled softmax(logits) * term_weights over valid tokens without full (B, L, V) allocation."""
    batch_size = seq_hidden.shape[0]
    vocab_size = int(lm.config.vocab_size)
    mask_2d = attention_mask[:, 1:]
    max_seq = int(mask_2d.shape[1])
    valid_lens = [int(v) for v in mask_2d.sum(dim=1).tolist()]

    non_empty = [(b, vl) for b, vl in enumerate(valid_lens) if vl > 0]
    if not non_empty:
        return torch.zeros((batch_size, vocab_size), dtype=seq_hidden.dtype, device=seq_hidden.device)

    flat_h = torch.cat([seq_hidden[b, 1 : 1 + vl] for b, vl in non_empty], dim=0)
    if term_weight_trans is not None:
        flat_tw = term_weight_trans(flat_h, is_query=is_query)
    else:
        flat_tw = torch.ones((flat_h.shape[0], 1), dtype=seq_hidden.dtype, device=seq_hidden.device)

    doc_ids_flat = torch.cat(
        [torch.full((vl,), b, dtype=torch.long, device=seq_hidden.device) for b, vl in non_empty]
    )
    out_lex = torch.full(
        (batch_size, vocab_size), float("-inf"), dtype=seq_hidden.dtype, device=seq_hidden.device
    )

    is_distilbert = hasattr(lm, "vocab_transform") and hasattr(lm, "vocab_projector")
    is_bert_head = hasattr(lm, "cls")

    for start in range(0, flat_h.shape[0], token_chunk_size):
        h_slice = flat_h[start : start + token_chunk_size]
        if is_distilbert:
            h_proj = lm.vocab_layer_norm(lm.activation(lm.vocab_transform(h_slice)))
            raw_logits = lm.vocab_projector(h_proj)
        elif is_bert_head:
            raw_logits = lm.cls(h_slice)
        else:
            raise AttributeError("Unsupported MLM head for chunked lexical projection")

        probs = torch.softmax(raw_logits, dim=-1)
        probs.mul_(flat_tw[start : start + token_chunk_size])
        d_slice = doc_ids_flat[start : start + token_chunk_size]
        for b in d_slice.unique().tolist():
            b_max = probs[d_slice == b].max(dim=0).values
            out_lex[b] = torch.maximum(out_lex[b], b_max)

    for b, vl in enumerate(valid_lens):
        if vl == 0:
            out_lex[b].zero_()
        elif vl < max_seq:
            out_lex[b].clamp_(min=0.0)
    return out_lex


class DHREncoder:
    """Encoder for castorini/dhr models returning (lexical_values, lexical_indices, semantic_vecs)."""

    def __init__(self, spec: DHRModelSpec, batch_size: int = 16, max_length: int = 512) -> None:
        self.spec = spec
        self.batch_size = batch_size
        self.max_length = max_length
        self._lm = None
        self._tokenizer = None
        self._pooler: LinearPooler | None = None
        self._term_weight_trans: LinearPooler | None = None
        self._device = torch.device("cpu")

    @property
    def model_name(self) -> str:
        return self.spec.model_name

    @property
    def variant(self) -> str:
        return self.spec.variant

    def _ensure_loaded(self) -> None:
        if self._lm is not None:
            return
        from transformers import AutoModelForMaskedLM, AutoTokenizer

        self._tokenizer = AutoTokenizer.from_pretrained(self.spec.model_name)
        self._lm = AutoModelForMaskedLM.from_pretrained(self.spec.model_name)
        self._lm.eval()
        self._lm.to(self._device)

        self._pooler = _load_pooler_from_hub_or_dir(
            self.spec.model_name, "pooler", self.spec.sem_dim
        )
        self._term_weight_trans = _load_pooler_from_hub_or_dir(
            self.spec.model_name, "TermWeightTrans", 1
        )
        if self._pooler is not None:
            self._pooler.to(self._device)
        if self._term_weight_trans is not None:
            self._term_weight_trans.to(self._device)

    @torch.no_grad()
    def encode_dhr(
        self,
        texts: Sequence[str],
        *,
        is_query: bool = False,
        show_progress: bool = False,
    ) -> tuple[np.ndarray, np.ndarray | None, np.ndarray]:
        """
        Encode texts into DHR components:
          - lex_values: float32 array (N, lex_dim)
          - lex_indices: int16 array (N, lex_dim) for 'delade', or None for 'agg'
          - sem_vecs: float32 array (N, sem_dim)
        """
        if not texts:
            empty_lex = np.zeros((0, self.spec.lex_dim), dtype=np.float32)
            empty_idx = (
                np.zeros((0, self.spec.lex_dim), dtype=np.int16)
                if self.spec.variant == "delade"
                else None
            )
            empty_sem = np.zeros((0, self.spec.sem_dim), dtype=np.float32)
            return empty_lex, empty_idx, empty_sem

        self._ensure_loaded()
        assert self._lm is not None and self._tokenizer is not None

        # Sort by character length so batches minimize padding overhead, then restore order.
        order = np.argsort([-len(t) for t in texts], kind="stable")
        sorted_texts = [texts[i] for i in order]

        lex_chunks: list[np.ndarray] = []
        idx_chunks: list[np.ndarray] = []
        sem_chunks: list[np.ndarray] = []

        iterator = range(0, len(sorted_texts), self.batch_size)
        if show_progress:
            from tqdm.auto import tqdm

            iterator = tqdm(iterator, desc=f"DHR [{self.spec.variant}]")

        with torch.inference_mode():
            for start in iterator:
                batch_texts = sorted_texts[start : start + self.batch_size]
                features = self._tokenizer(
                    batch_texts,
                    add_special_tokens=True,
                    padding="longest",
                    truncation=True,
                    max_length=self.max_length,
                    return_attention_mask=True,
                    return_tensors="pt",
                )
                features = {k: v.to(self._device) for k, v in features.items()}

                if hasattr(self._lm, "distilbert") and hasattr(self._lm, "vocab_projector"):
                    seq_hidden = self._lm.distilbert(**features).last_hidden_state
                    cls_hidden = seq_hidden[:, 0]
                    lex_vocab = _chunked_mlm_max_vocab(
                        self._lm,
                        seq_hidden,
                        features["attention_mask"],
                        self._term_weight_trans,
                        is_query=is_query,
                    )
                elif hasattr(self._lm, "bert") and hasattr(self._lm, "cls"):
                    seq_hidden = self._lm.bert(**features).last_hidden_state
                    cls_hidden = seq_hidden[:, 0]
                    lex_vocab = _chunked_mlm_max_vocab(
                        self._lm,
                        seq_hidden,
                        features["attention_mask"],
                        self._term_weight_trans,
                        is_query=is_query,
                    )
                else:
                    outputs = self._lm(**features, output_hidden_states=True, return_dict=True)
                    seq_hidden = outputs.hidden_states[-1]
                    cls_hidden = seq_hidden[:, 0]
                    logits = torch.softmax(outputs.logits[:, 1:], dim=-1)
                    mask = features["attention_mask"][:, 1:].unsqueeze(-1)
                    if self._term_weight_trans is not None:
                        term_weights = self._term_weight_trans(seq_hidden[:, 1:], is_query=is_query)
                    else:
                        term_weights = torch.ones_like(seq_hidden[:, 1:, :1])
                    logits.mul_(term_weights)
                    logits.mul_(mask)
                    lex_vocab = logits.max(dim=-2).values
                    del outputs, logits

                if self._pooler is not None:
                    sem_reps = self._pooler(cls_hidden, is_query=is_query)
                else:
                    sem_reps = cls_hidden[:, : self.spec.sem_dim]

                if self.spec.variant == "delade":
                    lex_vals, lex_idxs = densify_lexical(lex_vocab, dims=self.spec.lex_dim)
                    idx_chunks.append(lex_idxs.cpu().numpy().astype(np.int16))
                elif self.spec.variant == "agg":
                    lex_vals = aggregate_lexical(lex_vocab, dims=self.spec.lex_dim, full=True)
                else:
                    raise ValueError(f"Unsupported DHR variant: {self.spec.variant}")

                lex_chunks.append(lex_vals.cpu().numpy().astype(np.float32))
                sem_chunks.append(sem_reps.cpu().numpy().astype(np.float32))

        inv_order = np.argsort(order)
        lex_values = np.vstack(lex_chunks)[inv_order]
        sem_vecs = np.vstack(sem_chunks)[inv_order]
        lex_indices = np.vstack(idx_chunks)[inv_order] if idx_chunks else None
        return lex_values, lex_indices, sem_vecs


class DHRRetriever:
    """Single-model Dense Hybrid Representation retriever (DeLADE+[CLS] / Aggretriever)."""

    def __init__(
        self,
        encoder: DHREncoder,
        doc_ids: list[str],
        lex_values: np.ndarray,
        lex_indices: np.ndarray | None,
        sem_vecs: np.ndarray,
        faiss_index: faiss.Index,
        fingerprint: str,
        *,
        lamb: float = 1.0,
        gip_rerank_k: int = 1000,
    ) -> None:
        self.encoder = encoder
        self.doc_ids = doc_ids
        self.lex_values = lex_values
        self.lex_indices = lex_indices
        self.sem_vecs = sem_vecs
        self.faiss_index = faiss_index
        self.fingerprint = fingerprint
        self.lamb = lamb
        self.gip_rerank_k = gip_rerank_k

    @staticmethod
    def _build_faiss_ip(
        lex_values: np.ndarray,
        sem_vecs: np.ndarray,
        lamb: float,
    ) -> faiss.IndexFlatIP:
        combined = np.hstack([lex_values, lamb * sem_vecs]).astype(np.float32)
        index = faiss.IndexFlatIP(int(combined.shape[1]))
        if len(combined) > 0:
            index.add(combined)
        return index

    @classmethod
    def from_corpus(
        cls,
        corpus: Mapping[str, SciFactDocument],
        encoder: DHREncoder,
        *,
        lamb: float = 1.0,
        gip_rerank_k: int = 1000,
        cache_dir: str | Path | None = None,
        show_progress: bool = False,
    ) -> DHRRetriever:
        """Build or load cached DHR representations and FAISS candidate index."""
        doc_ids = list(corpus.keys())
        texts = [corpus[doc_id].full_text for doc_id in doc_ids]
        fingerprint = compute_corpus_fingerprint(
            doc_ids, texts, encoder.model_name, f"dhr:{encoder.variant}"
        )

        if cache_dir is not None:
            model_cache = Path(cache_dir) / model_slug(encoder.model_name)
            loaded = cls._try_load_cache(
                model_cache,
                encoder,
                fingerprint,
                lamb=lamb,
                gip_rerank_k=gip_rerank_k,
            )
            if loaded is not None:
                return loaded
            lex_values, lex_indices, sem_vecs = cls._encode_with_checkpoint(
                texts,
                encoder,
                model_cache=model_cache,
                fingerprint=fingerprint,
                show_progress=show_progress,
            )
        else:
            lex_values, lex_indices, sem_vecs = encoder.encode_dhr(
                texts, is_query=False, show_progress=show_progress
            )

        faiss_index = cls._build_faiss_ip(lex_values, sem_vecs, lamb=lamb)
        retriever = cls(
            encoder=encoder,
            doc_ids=doc_ids,
            lex_values=lex_values,
            lex_indices=lex_indices,
            sem_vecs=sem_vecs,
            faiss_index=faiss_index,
            fingerprint=fingerprint,
            lamb=lamb,
            gip_rerank_k=gip_rerank_k,
        )
        if cache_dir is not None:
            model_cache = Path(cache_dir) / model_slug(encoder.model_name)
            retriever.save(model_cache)
            ckpt = model_cache / "partial_checkpoint.npz"
            if ckpt.exists():
                ckpt.unlink()
        return retriever

    @staticmethod
    def _encode_with_checkpoint(
        texts: Sequence[str],
        encoder: DHREncoder,
        *,
        model_cache: Path,
        fingerprint: str,
        chunk_docs: int = 256,
        show_progress: bool = False,
    ) -> tuple[np.ndarray, np.ndarray | None, np.ndarray]:
        """Encode large corpora in resumable chunks so long CPU runs survive interruptions."""
        if len(texts) <= chunk_docs:
            return encoder.encode_dhr(texts, is_query=False, show_progress=show_progress)

        model_cache.mkdir(parents=True, exist_ok=True)
        ckpt_path = model_cache / "partial_checkpoint.npz"
        meta_path = model_cache / "partial_checkpoint.json"

        order = np.argsort([-len(t) for t in texts], kind="stable")
        sorted_texts = [texts[i] for i in order]
        n_docs = len(sorted_texts)

        done_count = 0
        lex_chunks: list[np.ndarray] = []
        idx_chunks: list[np.ndarray] = []
        sem_chunks: list[np.ndarray] = []

        if ckpt_path.exists() and meta_path.exists():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                if (
                    meta.get("fingerprint") == fingerprint
                    and meta.get("variant") == encoder.variant
                    and meta.get("num_docs") == n_docs
                ):
                    with np.load(ckpt_path) as data:
                        done_count = int(meta["done_count"])
                        lex_chunks.append(data["lex_values"])
                        sem_chunks.append(data["sem_vecs"])
                        if "lex_indices" in data:
                            idx_chunks.append(data["lex_indices"])
                    print(
                        f"  Resuming DHR [{encoder.variant}] from checkpoint {done_count}/{n_docs}",
                        flush=True,
                    )
            except Exception as exc:
                logger.warning("Ignoring invalid DHR checkpoint %s: %s", ckpt_path, exc)
                done_count = 0
                lex_chunks, idx_chunks, sem_chunks = [], [], []

        for start in range(done_count, n_docs, chunk_docs):
            end = min(n_docs, start + chunk_docs)
            batch_lex, batch_idx, batch_sem = encoder.encode_dhr(
                sorted_texts[start:end], is_query=False, show_progress=show_progress
            )
            lex_chunks.append(batch_lex)
            sem_chunks.append(batch_sem)
            if batch_idx is not None:
                idx_chunks.append(batch_idx)

            done_count = end
            if done_count < n_docs:
                merged_lex = np.vstack(lex_chunks)
                merged_sem = np.vstack(sem_chunks)
                save_kwargs: dict[str, np.ndarray] = {
                    "lex_values": merged_lex,
                    "sem_vecs": merged_sem,
                }
                if idx_chunks:
                    merged_idx = np.vstack(idx_chunks)
                    save_kwargs["lex_indices"] = merged_idx
                    idx_chunks = [merged_idx]
                lex_chunks = [merged_lex]
                sem_chunks = [merged_sem]

                tmp_ckpt = model_cache / "partial_checkpoint.tmp.npz"
                np.savez(tmp_ckpt, **save_kwargs)
                tmp_ckpt.replace(ckpt_path)
                meta_path.write_text(
                    json.dumps(
                        {
                            "fingerprint": fingerprint,
                            "variant": encoder.variant,
                            "num_docs": n_docs,
                            "done_count": done_count,
                        }
                    ),
                    encoding="utf-8",
                )
                print(
                    f"  Checkpoint saved for DHR [{encoder.variant}]: {done_count}/{n_docs}",
                    flush=True,
                )

        inv_order = np.argsort(order)
        lex_values = np.vstack(lex_chunks)[inv_order]
        sem_vecs = np.vstack(sem_chunks)[inv_order]
        lex_indices = np.vstack(idx_chunks)[inv_order] if idx_chunks else None
        if meta_path.exists():
            meta_path.unlink()
        return lex_values, lex_indices, sem_vecs

    @classmethod
    def _try_load_cache(
        cls,
        model_cache: Path,
        encoder: DHREncoder,
        expected_fingerprint: str,
        *,
        lamb: float,
        gip_rerank_k: int,
    ) -> DHRRetriever | None:
        manifest_path = model_cache / "manifest.json"
        lex_path = model_cache / "lex_values.npy"
        sem_path = model_cache / "sem_vecs.npy"
        ids_path = model_cache / "doc_ids.json"
        idx_file = model_cache / "lex_indices.npy"

        if not (manifest_path.exists() and lex_path.exists() and sem_path.exists() and ids_path.exists()):
            return None

        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if (
                manifest.get("fingerprint") != expected_fingerprint
                or manifest.get("variant") != encoder.variant
            ):
                return None

            doc_ids = json.loads(ids_path.read_text(encoding="utf-8"))
            lex_values = np.load(lex_path).astype(np.float32)
            sem_vecs = np.load(sem_path).astype(np.float32)
            lex_indices = np.load(idx_file).astype(np.int16) if idx_file.exists() else None
            faiss_index = cls._build_faiss_ip(lex_values, sem_vecs, lamb=lamb)
            return cls(
                encoder=encoder,
                doc_ids=doc_ids,
                lex_values=lex_values,
                lex_indices=lex_indices,
                sem_vecs=sem_vecs,
                faiss_index=faiss_index,
                fingerprint=expected_fingerprint,
                lamb=lamb,
                gip_rerank_k=gip_rerank_k,
            )
        except Exception as exc:
            logger.warning("Ignoring invalid DHR cache at %s: %s", model_cache, exc)
            return None

    def save(self, model_cache: str | Path) -> Path:
        target = Path(model_cache)
        target.mkdir(parents=True, exist_ok=True)
        np.save(target / "lex_values.npy", self.lex_values)
        np.save(target / "sem_vecs.npy", self.sem_vecs)
        if self.lex_indices is not None:
            np.save(target / "lex_indices.npy", self.lex_indices)
        (target / "doc_ids.json").write_text(json.dumps(self.doc_ids), encoding="utf-8")
        manifest = {
            "model_name": self.encoder.model_name,
            "variant": self.encoder.variant,
            "fingerprint": self.fingerprint,
            "num_docs": len(self.doc_ids),
            "lex_dim": int(self.lex_values.shape[1]) if self.lex_values.size else 0,
            "sem_dim": int(self.sem_vecs.shape[1]) if self.sem_vecs.size else 0,
        }
        (target / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        return target

    def retrieve(
        self, query: str, top_k: int = 10, *, lamb: float | None = None
    ) -> list[DHRScoredDoc]:
        if not query.strip() or top_k <= 0 or not self.doc_ids:
            return []
        return self.retrieve_batch({"q": query}, top_k=top_k, lamb=lamb)["q"]

    def retrieve_batch(
        self,
        queries: Mapping[str, str],
        top_k: int = 100,
        *,
        lamb: float | None = None,
        show_progress: bool = False,
    ) -> dict[str, list[DHRScoredDoc]]:
        """Retrieve using FAISS IP shortlist + exact GIP lexical/semantic decomposition."""
        if not queries or top_k <= 0 or not self.doc_ids:
            return {qid: [] for qid in queries}

        eff_lamb = self.lamb if lamb is None else lamb
        qids = list(queries.keys())
        q_texts = [queries[qid] for qid in qids]
        q_lex_vals, q_lex_idxs, q_sem_vecs = self.encoder.encode_dhr(
            q_texts, is_query=True, show_progress=show_progress
        )

        # FAISS inner-product shortlist (exact for Aggretriever; fast shortlist for DeLADE GIP).
        q_combined = np.hstack([q_lex_vals, eff_lamb * q_sem_vecs]).astype(np.float32)
        if self.lex_indices is not None and self.gip_rerank_k <= 0:
            # Brute-force GIP over the entire corpus without FAISS shortlisting.
            cand_indices = np.tile(np.arange(len(self.doc_ids)), (len(qids), 1))
        else:
            if self.lex_indices is not None:
                shortlist_k = min(len(self.doc_ids), max(top_k, self.gip_rerank_k))
            else:
                shortlist_k = min(len(self.doc_ids), top_k)

            if abs(eff_lamb - self.lamb) > 1e-6:
                all_lex = q_lex_vals @ self.lex_values.T
                all_sem = q_sem_vecs @ self.sem_vecs.T
                cand_indices = np.argsort(-(all_lex + eff_lamb * all_sem), axis=1)[:, :shortlist_k]
            else:
                _, cand_indices = self.faiss_index.search(q_combined, shortlist_k)

        results: dict[str, list[DHRScoredDoc]] = {}
        for row_idx, qid in enumerate(qids):
            cands = cand_indices[row_idx]
            cands = cands[(cands >= 0) & (cands < len(self.doc_ids))]
            if len(cands) == 0:
                results[qid] = []
                continue

            q_l = q_lex_vals[row_idx]
            q_s = q_sem_vecs[row_idx]
            cand_lex = self.lex_values[cands]
            cand_sem = self.sem_vecs[cands]

            if self.lex_indices is not None and q_lex_idxs is not None:
                # Exact Generalized Inner Product (GIP): sum only matching dense lexical buckets.
                matches = self.lex_indices[cands] == q_lex_idxs[row_idx]
                lex_scores = (cand_lex * matches) @ q_l
            else:
                lex_scores = cand_lex @ q_l

            sem_scores = cand_sem @ q_s
            total_scores = lex_scores + eff_lamb * sem_scores

            ranked_rows = [
                (
                    self.doc_ids[int(doc_idx)],
                    float(tot),
                    float(lex_sc),
                    float(sem_sc),
                )
                for doc_idx, tot, lex_sc, sem_sc in zip(
                    cands, total_scores, lex_scores, sem_scores
                )
            ]
            ranked_rows.sort(key=lambda item: (-item[1], item[0]))

            results[qid] = [
                DHRScoredDoc(
                    doc_id=doc_id,
                    score=tot,
                    rank=rank,
                    lexical_score=lex_sc,
                    semantic_score=sem_sc,
                )
                for rank, (doc_id, tot, lex_sc, sem_sc) in enumerate(
                    ranked_rows[:top_k], start=1
                )
            ]
        return results

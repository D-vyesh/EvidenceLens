"""BEIR SciFact dataset loader and scientific abstract sentence segmentation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Mapping

SCIFACT_DEFAULT_URL = (
    "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip"
)

_ABBREV_PLACEHOLDER = "<PRD>"
_NON_TERMINAL_ABBRS = (
    "Dr.",
    "Mr.",
    "Mrs.",
    "Ms.",
    "Prof.",
    "Fig.",
    "Figs.",
    "Eq.",
    "Eqs.",
    "Ref.",
    "Refs.",
    "No.",
    "Vol.",
    "pp.",
)
_MID_SENTENCE_ABBRS = ("et al.", "i.e.", "e.g.", "vs.", "ca.", "approx.")


@dataclass(frozen=True)
class SciFactDocument:
    """Normalized scientific abstract document."""

    doc_id: str
    title: str
    text: str
    full_text: str
    sentences: tuple[str, ...]


@dataclass(frozen=True)
class SciFactSplit:
    """BEIR dataset split containing corpus, queries, and relevance judgments."""

    name: str
    corpus: dict[str, SciFactDocument]
    queries: dict[str, str]
    qrels: dict[str, dict[str, int]]


def _protect_scientific_periods(text: str) -> str:
    """Temporarily replace periods in decimals and scientific abbreviations."""
    protected = re.sub(r"(?<=\d)\.(?=\d)", _ABBREV_PLACEHOLDER, text)
    for abbr in _NON_TERMINAL_ABBRS:
        protected = re.sub(
            rf"\b{re.escape(abbr)}",
            lambda m: m.group(0).replace(".", _ABBREV_PLACEHOLDER),
            protected,
        )
    for abbr in _MID_SENTENCE_ABBRS:
        # Protect when followed by lowercase text, digits, or punctuation (not a new capitalized sentence).
        protected = re.sub(
            rf"\b{re.escape(abbr)}(?=\s+[a-z0-9(\[,;])",
            lambda m: m.group(0).replace(".", _ABBREV_PLACEHOLDER),
            protected,
        )
    return protected


def _try_nltk_sent_tokenize(text: str) -> list[str] | None:
    """Use NLTK Punkt tokenizer only when local data is already present."""
    try:
        import nltk

        for resource in ("tokenizers/punkt_tab", "tokenizers/punkt"):
            try:
                nltk.data.find(resource)
                return [s.strip() for s in nltk.sent_tokenize(text) if s.strip()]
            except LookupError:
                continue
    except Exception:
        return None
    return None


def _regex_sent_tokenize(text: str) -> list[str]:
    """Abbreviation- and decimal-aware deterministic sentence splitter."""
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9(\[\"'“])", text)
    return [p.strip() for p in parts if p.strip()]


def split_sentences(text: str) -> list[str]:
    """Segment an abstract string into clean sentences."""
    cleaned = " ".join(text.split())
    if not cleaned:
        return []
    protected = _protect_scientific_periods(cleaned)
    raw_sents = _try_nltk_sent_tokenize(protected) or _regex_sent_tokenize(protected)
    return [s.replace(_ABBREV_PLACEHOLDER, ".").strip() for s in raw_sents if s.strip()]


def build_documents_from_dict(
    raw_corpus: Mapping[str, Mapping[str, object]],
) -> dict[str, SciFactDocument]:
    """Convert raw {doc_id: {'title': ..., 'text': ...}} entries to SciFactDocuments."""
    docs: dict[str, SciFactDocument] = {}
    for doc_id, payload in raw_corpus.items():
        title = str(payload.get("title") or "").strip()
        raw_text = payload.get("text") or ""
        if isinstance(raw_text, list):
            sentences = tuple(str(s).strip() for s in raw_text if str(s).strip())
            body = " ".join(sentences)
        else:
            body = str(raw_text).strip()
            sentences = tuple(split_sentences(body))

        full_text = f"{title}. {body}".strip(". ") if title else body
        if title and body:
            full_text = f"{title}. {body}"

        docs[str(doc_id)] = SciFactDocument(
            doc_id=str(doc_id),
            title=title,
            text=body,
            full_text=full_text,
            sentences=sentences if sentences else ((body,) if body else ()),
        )
    return docs


def ensure_scifact_downloaded(
    data_dir: str | Path = "data",
    url: str = SCIFACT_DEFAULT_URL,
) -> Path:
    """Download and unzip BEIR SciFact if not already present locally."""
    from beir.util import download_and_unzip

    target_root = Path(data_dir)
    dataset_dir = target_root / "scifact"
    corpus_file = dataset_dir / "corpus.jsonl"
    if corpus_file.exists():
        return dataset_dir

    target_root.mkdir(parents=True, exist_ok=True)
    extracted_dir = Path(download_and_unzip(url, str(target_root)))
    if not (extracted_dir / "corpus.jsonl").exists():
        raise RuntimeError(f"Expected corpus.jsonl in {extracted_dir}, download may be incomplete.")
    return extracted_dir


def load_scifact_corpus(data_folder: str | Path) -> dict[str, SciFactDocument]:
    """Load only the SciFact corpus documents from an extracted BEIR directory."""
    from beir.datasets.data_loader import GenericDataLoader

    raw_corpus = GenericDataLoader(data_folder=str(data_folder)).load_corpus()
    return build_documents_from_dict(raw_corpus)


def load_scifact_split(
    data_folder: str | Path,
    split: str = "test",
    corpus: dict[str, SciFactDocument] | None = None,
) -> SciFactSplit:
    """Load corpus, split queries, and split qrels from an extracted BEIR directory."""
    from beir.datasets.data_loader import GenericDataLoader

    loader = GenericDataLoader(data_folder=str(data_folder))
    raw_corpus, queries, qrels = loader.load(split=split)
    docs = corpus if corpus is not None else build_documents_from_dict(raw_corpus)
    clean_queries = {str(qid): str(text) for qid, text in queries.items()}
    clean_qrels = {
        str(qid): {str(did): int(rel) for did, rel in rels.items()}
        for qid, rels in qrels.items()
    }
    return SciFactSplit(name=split, corpus=docs, queries=clean_queries, qrels=clean_qrels)

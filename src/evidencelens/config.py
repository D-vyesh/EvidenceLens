"""Typed configuration loading and serialization for EvidenceLens."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass
class ProjectConfig:
    name: str = "EvidenceLens"
    version: str = "1.0.1"
    seed: int = 42


@dataclass
class DatasetConfig:
    name: str = "scifact"
    url: str = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip"
    data_dir: str = "data"
    validation_split: str = "train"
    test_split: str = "test"


@dataclass
class BM25Config:
    k1: float = 1.5
    b: float = 0.75
    remove_stopwords: bool = True
    keep_negations: bool = True


@dataclass
class DenseModelSpec:
    model_name: str
    query_prefix: str = ""
    doc_prefix: str = ""
    dim: int = 384


@dataclass
class DenseConfig:
    active_model_key: str = "bge-small"
    artifacts_dir: str = "artifacts"
    batch_size: int = 32
    index_type: str = "flat"
    ivf_nlist: int = 64
    ivf_nprobe: int = 8
    models: dict[str, DenseModelSpec] = field(
        default_factory=lambda: {
            "minilm-l6": DenseModelSpec(
                model_name="sentence-transformers/all-MiniLM-L6-v2",
                query_prefix="",
                doc_prefix="",
                dim=384,
            ),
            "bge-small": DenseModelSpec(
                model_name="BAAI/bge-small-en-v1.5",
                query_prefix="Represent this sentence for searching relevant passages: ",
                doc_prefix="",
                dim=384,
            ),
        }
    )

    @property
    def active_model(self) -> DenseModelSpec:
        if self.active_model_key not in self.models:
            raise KeyError(
                f"Unknown dense model key '{self.active_model_key}'. "
                f"Available: {list(self.models.keys())}"
            )
        return self.models[self.active_model_key]


@dataclass
class DHRModelSpec:
    model_name: str
    variant: str = "delade"  # "delade" (DeLADE+[CLS] + GIP) or "agg" (Aggretriever)
    lex_dim: int = 768
    sem_dim: int = 128
    max_length: int = 512


@dataclass
class DHRConfig:
    enabled: bool = True
    active_model_key: str = "dhr-delade"
    artifacts_dir: str = "artifacts/dhr"
    batch_size: int = 16
    lamb: float = 1.0
    gip_rerank_k: int = 1000
    models: dict[str, DHRModelSpec] = field(
        default_factory=lambda: {
            "dhr-delade": DHRModelSpec(
                model_name="jacklin/DeLADE-CLS-P",
                variant="delade",
                lex_dim=768,
                sem_dim=128,
                max_length=512,
            ),
            "dhr-agg": DHRModelSpec(
                model_name="jacklin/DistilBERT-AGG",
                variant="agg",
                lex_dim=640,
                sem_dim=128,
                max_length=512,
            ),
        }
    )

    @property
    def active_model(self) -> DHRModelSpec:
        if self.active_model_key not in self.models:
            raise KeyError(
                f"Unknown DHR model key '{self.active_model_key}'. "
                f"Available: {list(self.models.keys())}"
            )
        return self.models[self.active_model_key]


@dataclass
class RRFConfig:
    k: int = 60
    w_bm25: float = 1.0
    w_dense: float = 1.0
    fusion_depth: int = 100


@dataclass
class EvidenceConfig:
    alpha: float = 0.7
    top_sentences: int = 1


@dataclass
class EvaluationConfig:
    ks: list[int] = field(default_factory=lambda: [5, 10, 20])
    primary_k: int = 10
    reports_dir: str = "reports"


@dataclass
class AppConfig:
    project: ProjectConfig = field(default_factory=ProjectConfig)
    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    bm25: BM25Config = field(default_factory=BM25Config)
    dense: DenseConfig = field(default_factory=DenseConfig)
    dhr: DHRConfig = field(default_factory=DHRConfig)
    rrf: RRFConfig = field(default_factory=RRFConfig)
    evidence: EvidenceConfig = field(default_factory=EvidenceConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)


def resolve_path(path_value: str | Path, base_dir: Path | None = None) -> Path:
    """Resolve a relative path against the project root (or a custom base directory)."""
    path = Path(path_value)
    if path.is_absolute():
        return path
    root = base_dir if base_dir is not None else PROJECT_ROOT
    return (root / path).resolve()


def _parse_models(raw_models: dict[str, dict[str, Any]] | None) -> dict[str, DenseModelSpec]:
    if not raw_models:
        return DenseConfig().models
    return {key: DenseModelSpec(**spec) for key, spec in raw_models.items()}


def _parse_dhr_models(raw_models: dict[str, dict[str, Any]] | None) -> dict[str, DHRModelSpec]:
    if not raw_models:
        return DHRConfig().models
    return {key: DHRModelSpec(**spec) for key, spec in raw_models.items()}


def load_config(config_path: str | Path | None = None) -> AppConfig:
    """Load an AppConfig from YAML, falling back to configs/default.yaml."""
    path = (
        resolve_path(config_path)
        if config_path is not None
        else PROJECT_ROOT / "configs" / "default.yaml"
    )
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")

    with path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}

    dense_raw = dict(raw.get("dense", {}))
    models_raw = dense_raw.pop("models", None)
    dense_cfg = DenseConfig(**dense_raw, models=_parse_models(models_raw))

    dhr_raw = dict(raw.get("dhr", {}))
    dhr_models_raw = dhr_raw.pop("models", None)
    dhr_cfg = DHRConfig(**dhr_raw, models=_parse_dhr_models(dhr_models_raw))

    return AppConfig(
        project=ProjectConfig(**raw.get("project", {})),
        dataset=DatasetConfig(**raw.get("dataset", {})),
        bm25=BM25Config(**raw.get("bm25", {})),
        dense=dense_cfg,
        dhr=dhr_cfg,
        rrf=RRFConfig(**raw.get("rrf", {})),
        evidence=EvidenceConfig(**raw.get("evidence", {})),
        evaluation=EvaluationConfig(**raw.get("evaluation", {})),
    )


def save_config(cfg: AppConfig, output_path: str | Path) -> Path:
    """Persist an AppConfig instance cleanly as YAML."""
    out = resolve_path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(asdict(cfg), handle, sort_keys=False)
    return out

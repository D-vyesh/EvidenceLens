# Changelog

All notable changes to **EvidenceLens** are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.0.1] - 2026-12-05

### Added
- **Streamlit Community Cloud Deployment Support:** Tracked active `configs/locked.yaml` runtime assets (`data/scifact`, `BAAI/bge-small-en-v1.5` FAISS flat index, and `jacklin/DeLADE-CLS-P` DHR representations) for fast zero-rebuild startup.
- **On-Demand DHR Loading:** Added `include_dhr: bool = True` to `EvidenceLensEngine.warmup()` and updated `app/streamlit_app.py` to warm only the dense bi-encoder at startup while lazy-loading DHR on first DHR query.
- **Release Automation & Documentation:** Added `CHANGELOG.md` and `.github/workflows/release.yml` for automated test verification, Python package builds, and GitHub Releases on version tags.

### Changed
- **CPU-First Dependency Pinning:** Updated `requirements.txt` to install `torch==2.11.0+cpu` from the PyTorch CPU index (non-macOS) and bumped `pandas` to `2.2.3` for pre-built Linux wheel support across Python 3.11–3.13.
- **Version Metadata:** Updated package, config, and documentation references to `1.0.1`.

## [0.1.0] - 2026-12-04

### Added
- **Two-Stage Hybrid Retrieval Pipeline:** Unified `EvidenceLensEngine` combining Okapi BM25 (`k1=0.9`, `b=0.75`, negation retention), contrastive dense search (`BAAI/bge-small-en-v1.5` + FAISS `IndexFlatIP`/`IndexIVFFlat`), and Weighted RRF (`k=20`, `w_bm25=0.3`, `w_dense=0.7`, `fusion_depth=100`).
- **Dense Hybrid Representations (`castorini/dhr`):** Native inference for `jacklin/DeLADE-CLS-P` (with collision-free GIP reranking) and `jacklin/DistilBERT-AGG` (`DOI: 10.1145/3582426`).
- **Stage 2 Evidence Extraction:** Single-batched sentence scoring blending dense cosine similarity and claim-token overlap (`alpha=0.7`) with XSS-safe `<mark>` highlighting.
- **Validation-First Reproducibility & Benchmarks:** 44-trial `train`-split sweeps (`809` queries) locked into `configs/locked.yaml` and evaluated on the zero-overlap BEIR SciFact `test` split (`300` queries, `5,183` abstracts), reaching **0.7211 nDCG@10** and **0.8612 Recall@10** for Hybrid RRF.
- **Interactive Web App & Test Suite:** Two-tab Streamlit interface (`Evidence Search` + `Benchmark & Ablation`) and 19 offline automated tests across 8 `pytest` suites.

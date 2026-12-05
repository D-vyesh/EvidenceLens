# EvidenceLens

**Hybrid Evidence Retrieval & Sentence-Level Rationale Extraction for Scientific Claims**

[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![Benchmark: BEIR SciFact](https://img.shields.io/badge/Benchmark-BEIR%20SciFact-0F766E)](https://github.com/allenai/scifact)
[![Research Basis: DOI 10.1145/3582426](https://img.shields.io/badge/DOI-10.1145%2F3582426-1E3A8A)](https://doi.org/10.1145/3582426)
[![Tests: 19 Passed](https://img.shields.io/badge/Tests-19%20Passed%20%288%20Suites%29-16A34A)](tests)
[![Release: v1.0.1](https://img.shields.io/badge/Release-v1.0.1-2563EB)](https://github.com/D-vyesh/EvidenceLens/releases/tag/v1.0.1)
[![License: MIT](https://img.shields.io/badge/License-MIT-475569)](LICENSE)

EvidenceLens is a modular, reproducible scientific Information Retrieval (IR) engine that retrieves relevant biomedical abstracts for natural-language scientific claims and isolates candidate rationale sentences with safe term highlighting. Grounded in the unified lexical–semantic matching framework of **Lin & Lin (ACM TOIS 2023, [`10.1145/3582426`](https://doi.org/10.1145/3582426))**, it pairs a production **BM25 + Contrastive Bi-Encoder + Weighted RRF** pipeline with native single-model **Dense Hybrid Representations (`castorini/dhr`)** and a two-stage batched sentence extractor.

---

## Table of Contents

- [Problem Statement & Retrieval Scope](#problem-statement--retrieval-scope)
- [System Architecture](#system-architecture)
  - [1. End-to-End Two-Stage Retrieval & Offline Indexing](#1-end-to-end-two-stage-retrieval--offline-indexing)
  - [2. Internal Dense Hybrid Representation Architecture (`dhr.py`)](#2-internal-dense-hybrid-representation-architecture-dhrpy)
  - [3. Online Query Execution & Stage 2 Extraction Sequence](#3-online-query-execution--stage-2-extraction-sequence)
  - [4. Validation-First Reproducibility Workflow](#4-validation-first-reproducibility-workflow)
- [Core Retrieval & NLP Design](#core-retrieval--nlp-design)
- [Benchmark Results (BEIR SciFact)](#benchmark-results-beir-scifact)
- [Repository Structure](#repository-structure)
- [Installation & Usage](#installation--usage)
- [Configuration & Verification](#configuration--verification)
- [References](#references)

---

## Problem Statement & Retrieval Scope

Scientific claims and peer-reviewed abstracts exhibit a **dual retrieval failure mode** when served by any single ranking paradigm:

1. **Vocabulary Mismatch (Sparse Lexical Alone):** Claims phrased in everyday medical terms (e.g., *"heart attack prevention"*) share zero lexical overlap with research abstracts phrased clinically (e.g., *"myocardial infarction risk reduction"*).
2. **Entity & Negation Dilution (Dense Bi-Encoders Alone):** Compressing an entire ~215-word abstract into a single 384-dimensional vector dilutes exact rare identifiers (`miR-145` vs. `miR-21`, `UreA`, `UreB`, `UCB T cells`, `Vitamin D`) and negation cues (`not`, `without`, `against`).

EvidenceLens resolves both failure modes with a **two-stage architecture** across four selectable retrieval modes (`hybrid`, `dhr`, `bm25`, `dense`):
- **Stage 1 (Abstract Retrieval):** Combines exact sparse lexical signals with contrastive dense representations—either via Weighted Reciprocal Rank Fusion (`BM25 + BGE-small`) or single-model Dense Hybrid Representations (`DeLADE+[CLS]` / `Aggretriever`).
- **Stage 2 (Candidate Rationale Extraction):** Scores and highlights individual sentences inside the top-$K$ retrieved abstracts using a convex blend of dense cosine similarity and claim-token overlap.

> **Scope Note:** EvidenceLens focuses strictly on **evidence abstract retrieval and candidate rationale sentence ranking** for human verification. Automated claim veracity / NLI classification (`SUPPORTS` / `REFUTES` / `NEI`) is intentionally outside v1.0.1 scope.

---

## System Architecture

### 1. End-to-End Two-Stage Retrieval & Offline Indexing

EvidenceLens decouples offline corpus preparation and cryptographic artifact caching from low-latency online claim execution inside [`EvidenceLensEngine`](src/evidencelens/pipeline.py).

```mermaid
flowchart TB
    subgraph Offline["Offline Corpus Ingestion & Index Caching"]
        direction LR
        Raw[("BEIR SciFact<br/>5,183 Abstracts")] --> Loader["scifact_loader.py<br/>Protected Decimal & Abbrev.<br/>Sentence Segmentation"]
        Loader --> BM25Idx["BM25Retriever<br/>Okapi Inverted Index<br/>(k1=0.9, b=0.75, negations kept)"]
        Loader --> DenseEnc["SentenceTransformerEncoder<br/>BAAI/bge-small-en-v1.5 (384-d)<br/>L2 Normalize"] --> FAISSIdx[("FAISS Index + Cache<br/>IndexFlatIP / IndexIVFFlat<br/>SHA-256 manifest.json")]
        Loader --> DHREnc["DHREncoder (castorini/dhr)<br/>Chunked MLM + LinearPooler<br/>Resumable Checkpoint (.npz)"] --> DHRCache[("DHR Artifacts + FAISS<br/>lex_values, lex_indices, sem_vecs<br/>SHA-256 manifest.json")]
    end

    subgraph Online["Online Two-Stage Query Execution (EvidenceLensEngine.search)"]
        direction LR
        Claim["Scientific Claim Query"] --> Router{"Retrieval Mode"}
        Router -->|"hybrid"| S1BM25["Stage 1A: BM25<br/>Top-100 Sparse List"]
        Router -->|"hybrid"| S1Dense["Stage 1B: FAISS IP<br/>Asymmetric Query Prefix<br/>Top-100 Dense List"]
        S1BM25 --> RRF["Weighted RRF<br/>k=20, w_bm25=0.3, w_dense=0.7<br/>Deterministic Tie-Break"]
        S1Dense --> RRF
        Router -->|"dhr"| S1DHR["DHRRetriever<br/>FAISS IP Shortlist + GIP Rerank<br/>s_lex + lambda * s_sem"]
        Router -->|"bm25 / dense"| S1Single["Single-Retriever Baseline"]
        RRF --> TopDocs["Top-K Candidate Abstracts"]
        S1DHR --> TopDocs
        S1Single --> TopDocs
        TopDocs --> Stage2["EvidenceExtractor<br/>Single Batched Sentence Encode<br/>alpha * sem + (1 - alpha) * lex<br/>html.escape + ev-mark"]
        Stage2 --> UI["SearchResponse -> Streamlit UI<br/>Provenance Pills + Highlighted Rationale"]
    end

    BM25Idx -.-> S1BM25
    FAISSIdx -.-> S1Dense
    DHRCache -.-> S1DHR
    BM25Idx -.-> S1Single
    FAISSIdx -.-> S1Single
```

---

### 2. Internal Dense Hybrid Representation Architecture (`dhr.py`)

[`src/evidencelens/retrieval/dhr.py`](src/evidencelens/retrieval/dhr.py) implements inference for **Dense Hybrid Representations (DHR)** from **Lin & Lin (2023, [`10.1145/3582426`](https://doi.org/10.1145/3582426))**, supporting both **`DeLADE+[CLS]`** (`jacklin/DeLADE-CLS-P`) and **`Aggretriever`** (`jacklin/DistilBERT-AGG`) checkpoints within one unified pipeline:

```mermaid
flowchart LR
    Text["Claim or Document Text"] --> Tok["HF AutoTokenizer<br/>Length-Sorted Batching<br/>max_length=512"]
    Tok --> LM["Transformer MaskedLM Backbone<br/>BERT / DistilBERT"]

    LM -->|"seq_hidden[:, 0]"| Pooler["LinearPooler (pooler.pt)<br/>linear_q / linear_p"]
    Pooler --> SemVec["Dense Semantic Vector<br/>sem_vecs (R^128)"]

    LM -->|"seq_hidden[:, 1:]"| ChunkedMLM["_chunked_mlm_max_vocab<br/>softmax(MLM logits) * TermWeightTrans<br/>Token Max-Pool -> R^30522"]

    ChunkedMLM -->|"variant = 'delade'"| Densify["cal_remove_dim + densify_lexical<br/>Strided Max-Pooling (dims=768)"]
    Densify --> DeladeOut["lex_values (float32, 768-d)<br/>lex_indices (int16, 768-d)"]

    ChunkedMLM -->|"variant = 'agg'"| Aggregate["aggregate_lexical (full=True)<br/>Signed Even/Odd Bucket Folding<br/>dims=640"]
    Aggregate --> AggOut["Signed lex_values (float32, 640-d)<br/>lex_indices = None"]

    DeladeOut --> FAISS_Short["FAISS IndexFlatIP Shortlist<br/>concat(lex_values, lambda * sem_vecs)<br/>Top gip_rerank_k (1000)"]
    SemVec --> FAISS_Short
    FAISS_Short --> GIP["Exact Generalized Inner Product<br/>Mask: doc_lex_idx == q_lex_idx<br/>Eliminates Bucket Collisions"]

    AggOut --> FAISS_Agg["Exact FAISS IndexFlatIP<br/>concat(lex_values, lambda * sem_vecs)"]
    SemVec --> FAISS_Agg

    GIP --> ScoreOut["DHRScoredDoc<br/>score = lexical_score + lambda * semantic_score<br/>Full Lexical / [CLS] Breakdown in UI"]
    FAISS_Agg --> ScoreOut
```

**Key Internal Optimizations in `dhr.py`:**
- **Memory-Bounded Lexical Projection (`_chunked_mlm_max_vocab`):** Evaluates the vocabulary projection (`vocab_size = 30,522`) over slices of `token_chunk_size = 512` non-padding tokens rather than materializing `(batch, seq_len, vocab_size)` tensors in RAM.
- **Collision-Free GIP Reranking:** When `variant == "delade"`, FAISS `IndexFlatIP` efficiently shortlists top `gip_rerank_k = 1000` candidates (or full brute-force when `gip_rerank_k <= 0`), after which exact coordinate-bucket equality (`self.lex_indices[cands] == q_lex_idxs`) eliminates cross-token hash collisions.
- **Resumable Disk Checkpointing (`_encode_with_checkpoint`):** Long CPU corpus encoding writes atomic `.npz` checkpoints every 256 documents and persists SHA-256-verified `lex_values.npy`, `lex_indices.npy`, `sem_vecs.npy`, and `manifest.json` under `artifacts/dhr/`.

---

### 3. Online Query Execution & Stage 2 Extraction Sequence

[`EvidenceLensEngine.search()`](src/evidencelens/pipeline.py) preserves per-retriever rank provenance alongside wall-clock telemetry (`retrieval_ms`, `evidence_ms`, `total_ms`) and isolates evidence sentences in a single batched bi-encoder pass.

```mermaid
sequenceDiagram
    actor User as Streamlit UI
    participant Engine as EvidenceLensEngine
    participant BM25 as BM25Retriever
    participant Dense as DenseRetriever (FAISS)
    participant RRF as reciprocal_rank_fusion
    participant Ext as EvidenceExtractor

    User->>Engine: search(claim, mode="hybrid", top_k=5)
    par Stage 1A (Sparse) and Stage 1B (Dense)
        Engine->>BM25: retrieve(claim, top_k=fusion_depth=100)
        BM25-->>Engine: Top-100 ScoredDoc list (~34 ms)
    and
        Engine->>Dense: retrieve(claim, top_k=fusion_depth=100)
        Note right of Dense: Prepends BGE query_prefix,<br/>L2-normalizes, searches IndexFlatIP
        Dense-->>Engine: Top-100 ScoredDoc list (~56 ms)
    end
    Engine->>RRF: reciprocal_rank_fusion(bm25, dense, k=20, w=0.3/0.7)
    RRF-->>Engine: Top-K HybridCandidate with provenance (~0.57 ms)
    Engine->>Ext: extract_for_documents(claim, top_docs, alpha=0.7, top_n=1)
    Note right of Ext: Flattens all sentences across top-K docs,<br/>runs 1 batched encode(), blends<br/>0.7 * clip(dot,0,1) + 0.3 * lexical_overlap
    Ext->>Ext: highlight_sentence_html() -> html.escape BEFORE mark-tag wrap
    Ext-->>Engine: Ranked EvidenceSentence per abstract
    Engine-->>User: SearchResponse (hits, provenance pills, stage timings)
```

---

### 4. Validation-First Reproducibility Workflow

Hyperparameter selection, configuration locking, and held-out benchmarking are strictly separated by CLI scripts in [`scripts/`](scripts) to prevent test-split leakage.

```mermaid
flowchart LR
    DefaultCfg["configs/default.yaml"] --> DL["scripts/download_data.py<br/>Verify 5,183 docs, 0 split overlap"]
    DL --> Build["scripts/build_indexes.py<br/>Cache Dense FAISS & DHR Artifacts"]
    Build --> Val["scripts/run_validation.py<br/>train Split (N = 809 Queries)"]
    Val -->|"Lexicographic winner:<br/>(nDCG@10, Recall@10, MRR@10)"| Locked["configs/locked.yaml +<br/>reports/validation_results.json"]
    Locked -->|"Single held-out pass"| Eval["scripts/run_evaluation.py<br/>test Split (N = 300 Queries)"]
    Eval --> Reports["reports/test_evaluation.json +<br/>reports/evaluation_summary.md"]
    Locked --> App["app/streamlit_app.py<br/>Interactive Search & Benchmark Dashboard"]
    Reports --> App
```

---

## Core Retrieval & NLP Design

| Component | Module | Mechanism & Key Hyperparameters |
|---|---|---|
| **Scientific Tokenization** | [`preprocessing.py`](src/evidencelens/retrieval/preprocessing.py) | Regex `[a-z0-9]+` with domain stopwords excluding single-letter biomedical terms (`d`, `t`, `mir`) and optional negation retention (`against`, `neither`, `no`, `nor`, `not`, `without`). |
| **Sentence Segmentation** | [`scifact_loader.py`](src/evidencelens/data/scifact_loader.py) | Protects decimal figures (`0.88`, `p < 0.05`) and scientific abbreviations (`Dr.`, `Fig.`, `Eq.`, `et al.`, `i.e.`, `e.g.`, `vs.`) with placeholder masking before NLTK Punkt / regex splitting. |
| **Sparse Lexical Retrieval** | [`bm25.py`](src/evidencelens/retrieval/bm25.py) | `BM25Okapi` over concatenated `title + abstract` with tuned validation parameters `k1=0.9`, `b=0.75`, `remove_stopwords=true`, `keep_negations=true`. |
| **Dense Bi-Encoder & FAISS** | [`dense.py`](src/evidencelens/retrieval/dense.py) | Asymmetric query prefixing for `BAAI/bge-small-en-v1.5` (`384-d`), safe zero-guarded L2 normalization, exact `IndexFlatIP` or approximate `IndexIVFFlat` (`nlist=64`, `nprobe=8`), SHA-256 `manifest.json` invalidation. |
| **Weighted RRF** | [`rrf.py`](src/evidencelens/retrieval/rrf.py) | Computes $\text{RRF}(d) = \sum_{m} \frac{w_m}{k + r_m(d)}$ across `fusion_depth=100` (`k=20`, `w_bm25=0.3`, `w_dense=0.7`) with deterministic tie-breaking on best individual rank then document ID. |
| **Dense Hybrid Rep. (DHR)** | [`dhr.py`](src/evidencelens/retrieval/dhr.py) | Native inference for `castorini/dhr` checkpoints (`jacklin/DeLADE-CLS-P`, `jacklin/DistilBERT-AGG`), combining chunked MLM lexical densification/aggregation with `[CLS]` projections and collision-free GIP reranking. |
| **Stage 2 Evidence Extraction** | [`extractor.py`](src/evidencelens/evidence/extractor.py) | Computes $S_{\text{sent}}(s_i, Q) = \alpha \cdot \mathrm{clip}(\vec{v}_{s_i}\cdot \vec{u}_Q, 0, 1) + (1 - \alpha)\cdot \frac{\lvert T(s_i)\cap T(Q)\rvert}{\lvert T(Q)\rvert}$ ($\alpha=0.7$) across all top-$K$ sentences in a single batched encoder call, escaping HTML entities before inserting `<mark class="ev-mark">` tags. |
| **IR Metrics & Parity** | [`metrics.py`](src/evidencelens/evaluation/metrics.py) | Exact `nDCG@K`, `Recall@K`, and `MRR@K` ($K \in \{5, 10, 20\}$) verified against `pytrec_eval-terrier` on the 300-query test set and 809-query validation set. |

---

## Benchmark Results (BEIR SciFact)

All production hyperparameters were selected strictly on the BEIR SciFact **`train`** split (`809` claims, `5,183` abstracts) via 44 validation sweeps (12 BM25 configurations, 2 dense bi-encoder models, 24 RRF configurations, and 6 `castorini/dhr` trials across `DeLADE-CLS-P` / `DistilBERT-AGG` and $\lambda \in \{0.5, 1.0, 1.5\}$), frozen into [`configs/locked.yaml`](configs/locked.yaml), and evaluated in one pass on the zero-overlap **`test`** split (`300` claims).

### Held-Out Test Split Performance (`test`, N = 300)

| Method | nDCG@5 | nDCG@10 | nDCG@20 | Recall@10 | Recall@20 | MRR@10 | Mean / P95 Latency (ms/q) |
|---|---:|---:|---:|---:|---:|---:|---:|
| BM25 (Okapi: `k1=0.9`, `b=0.75`, `sw=true`) | 0.6463 | 0.6663 | 0.6769 | 0.7841 | 0.8226 | 0.6357 | 25.59 / 43.32 |
| Dense (`BAAI/bge-small-en-v1.5`, `IndexFlatIP`) | 0.6823 | 0.7057 | 0.7181 | 0.8296 | 0.8763 | 0.6725 | 39.89 / 48.49 |
| DHR (`jacklin/DeLADE-CLS-P`, `10.1145/3582426`) | 0.6815 | 0.7036 | 0.7141 | 0.8238 | 0.8630 | 0.6748 | 71.40 / 93.71 |
| **Hybrid RRF (BM25 + Dense: `k=20`, `w=0.3/0.7`)** | **0.6914** | **0.7211** | **0.7314** | **0.8612** | **0.9009** | **0.6837** | **65.92 / 92.25** |
| **Hybrid Gain vs. BM25 / vs. Dense / vs. DHR** | +0.0451 / +0.0091 / +0.0099 | **+8.2%** / **+2.2%** / **+2.5%** | +0.0545 / +0.0133 / +0.0173 | **+9.8%** / **+3.8%** / **+4.5%** | +0.0783 / +0.0246 / +0.0379 | +0.0480 / +0.0112 / +0.0089 | Single-pass RRF fusion |

### Validation Model Selection (`train`, N = 809) & Paired Query Analysis (`test`, N = 300)

- **Bi-Encoder Selection on Validation:** `BAAI/bge-small-en-v1.5` (`0.7477` nDCG@10, `0.8732` Recall@10, `0.7148` MRR@10) outperformed `sentence-transformers/all-MiniLM-L6-v2` (`0.6602` nDCG@10, `0.7856` Recall@10, `0.6262` MRR@10) by **+0.0875 nDCG@10 (+13.25% relative)** at the same 384-d index footprint, and Weighted RRF reached **0.7588 nDCG@10 / 0.9144 Recall@20** on validation.
- **DHR Selection on Validation (`castorini/dhr`):** `jacklin/DeLADE-CLS-P` (`variant=delade`, $\lambda=1.0$: `0.7144` nDCG@10, `0.8225` Recall@10, `0.6862` MRR@10) outperformed `jacklin/DistilBERT-AGG` (`variant=agg`, $\lambda=1.0$: `0.6604` nDCG@10, `0.7608` Recall@10, `0.6347` MRR@10) by **+0.0540 nDCG@10 (+8.18% relative)**, confirming that collision-free GIP reranking over densified lexical slots beats single-vector signed folding on zero-shot biomedical retrieval.
- **Paired Per-Query nDCG@10 Outcomes (`test`):**
  - **Hybrid RRF vs. BM25:** `84` wins · `174` ties · `42` losses (**2.0:1** win–loss ratio)
  - **Hybrid RRF vs. Dense:** `45` wins · `224` ties · `31` losses (**1.45:1** win–loss ratio)
  - **DHR (`DeLADE-CLS-P`) vs. BM25:** `71` wins · `185` ties · `44` losses (**1.61:1** win–loss ratio)
  - **Hybrid RRF vs. DHR:** `58` wins · `199` ties · `43` losses (**1.35:1** win–loss ratio)
- **Qualitative Rescue Examples from [`reports/test_evaluation.json`](reports/test_evaluation.json):**
  - **Consensus Promotion to Rank #1:** Claim `1245` (*"The one-child policy has been successful in lowering population growth."*) promoted from BM25 `0.3869` and Dense `0.6309` to **Hybrid `1.0000`**; Claim `75` (*"Active H. pylori urease ... UreA and UreB"*) promoted from `0.6309` / `0.6309` to **Hybrid `1.0000`**.
  - **Deep-Pool Rescue into Top-10:** Claims `821` (*"N-terminal cleavage reduces..."*), `820` (*"N-terminal cleavage increases..."*), and `1316` (*"Transferred UCB T cells..."*) scored `0.0000` nDCG@10 in both individual retrievers, yet consensus within `fusion_depth=100` lifted them to **Hybrid `0.3333`**, **`0.3155`**, and **`0.3010`** respectively.

---

## Repository Structure

```text
EvidenceLens/
├── app/
│   └── streamlit_app.py                  # Interactive 2-tab web UI (Evidence Search + Benchmark & Ablation)
├── configs/
│   ├── default.yaml                      # Default pipeline settings including dense & DHR model specs
│   └── locked.yaml                       # Frozen validation winners evaluated on held-out test split
├── reports/
│   ├── validation_results.json           # Full 38-trial validation sweep results (809 train claims)
│   ├── test_evaluation.json              # Locked held-out test metrics, paired stats, and rescue cases
│   ├── evaluation_summary.md             # Auto-generated Markdown summary of held-out test results
│   └── EvidenceLens_IT550_Project_Report.pdf  # Comprehensive technical project report
├── scripts/
│   ├── download_data.py                  # BEIR SciFact downloader & split/qrel coverage verifier
│   ├── build_indexes.py                  # Pre-builds and SHA-256 caches Dense FAISS & DHR artifacts
│   ├── run_validation.py                 # Grid sweeps on train split -> writes configs/locked.yaml
│   └── run_evaluation.py                 # Single-pass held-out test benchmark -> reports/test_evaluation.json
├── src/evidencelens/
│   ├── config.py                         # Typed dataclasses (BM25Config, DenseConfig, DHRConfig, RRFConfig)
│   ├── pipeline.py                       # Unified EvidenceLensEngine (hybrid / dhr / bm25 / dense + Stage 2)
│   ├── data/scifact_loader.py            # Corpus loader & decimal/abbreviation-safe sentence splitter
│   ├── retrieval/
│   │   ├── base.py                       # ScoredDoc, HybridCandidate, EvidenceSentence, SearchHit, SearchResponse
│   │   ├── preprocessing.py              # Scientific alphanumeric tokenizer & negation retention
│   │   ├── bm25.py                       # BM25Okapi sparse retriever
│   │   ├── dense.py                      # SentenceTransformerEncoder, FAISS Flat/IVF, SHA-256 manifest cache
│   │   ├── dhr.py                        # castorini/dhr DHREncoder & DHRRetriever (DeLADE+[CLS] & Aggretriever)
│   │   └── rrf.py                        # Weighted Reciprocal Rank Fusion with rank provenance
│   ├── evidence/extractor.py             # Batched Stage 2 sentence scorer & XSS-safe HTML highlighter
│   └── evaluation/
│       ├── metrics.py                    # nDCG@K, Recall@K, MRR@K (parity-checked with pytrec_eval)
│       └── evaluator.py                  # Timed benchmarking, paired win/tie/loss, qualitative extractor
├── tests/                                # 8 pytest modules (19 unit, integration & Streamlit AppTest cases)
├── .streamlit/config.toml                # Disables file watcher inspection of lazy PyTorch modules
├── EvidenceLens_IT550_Project_Overview.pptx
├── pyproject.toml                        # Package metadata (evidencelens v1.0.1) & pytest config
└── requirements.txt                      # Exact pinned reproducibility dependencies
```

---

## Installation & Usage

### 1. Environment Setup

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install --no-deps -e .
```

*(Note: Core dependencies are pinned in [`requirements.txt`](requirements.txt) for Python `>=3.9`, tested on Python `3.11.9` with `sentence-transformers==6.3.0`, `faiss-cpu==1.16.0`, `rank-bm25==0.2.2`, `torch==2.11.0`, and `streamlit==1.68.0`.)*

### 2. Download Data & Pre-Build Retrieval Indexes

```powershell
# Download and verify BEIR SciFact (5,183 abstracts, 0 split overlap)
.\.venv\Scripts\python.exe scripts\download_data.py

# Pre-build and SHA-256 cache all Dense FAISS indexes and DHR indexes
.\.venv\Scripts\python.exe scripts\build_indexes.py

# Optional: build only Dense FAISS indexes (skip downloading DHR checkpoints)
.\.venv\Scripts\python.exe scripts\build_indexes.py --skip-dhr --models bge-small

# Optional: build only a specific DHR checkpoint (dhr-delade or dhr-agg)
.\.venv\Scripts\python.exe scripts\build_indexes.py --skip-dense --dhr-models dhr-delade
```

### 3. Validation Tuning & Held-Out Benchmarking

```powershell
# Run validation parameter sweeps on train split and update configs/locked.yaml
.\.venv\Scripts\python.exe scripts\run_validation.py

# Run single held-out evaluation pass on test split -> reports/test_evaluation.json
.\.venv\Scripts\python.exe scripts\run_evaluation.py --config configs/locked.yaml
```

### 4. Launch the Interactive Web Application

```powershell
.\.venv\Scripts\streamlit.exe run app\streamlit_app.py
```

The **Evidence Search** tab exposes live switching between **Hybrid (BM25 + Dense RRF)**, **DHR (`castorini/dhr · 10.1145/3582426`)**, **BM25**, and **Dense**, with interactive controls for `Top-K`, RRF constant `k`, `w_bm25`, `w_dense`, DHR semantic weight $\lambda$, and Stage 2 $\alpha$. The **Benchmark & Ablation** tab renders interactive metrics and locked configuration views directly from [`reports/`](reports).

### 5. Programmatic Python API

```python
from evidencelens.pipeline import EvidenceLensEngine

engine = EvidenceLensEngine.from_config("configs/locked.yaml")
engine.warmup()

# Run Stage 1 Hybrid RRF + Stage 2 Sentence Extraction
response = engine.search(
    "Vitamin D supplementation prevents heart attack.",
    mode="hybrid",
    top_k=5,
)
for hit in response.hits:
    print(f"#{hit.rank} doc={hit.doc_id} RRF={hit.rrf_score:.4f} (BM25 #{hit.bm25_rank}, Dense #{hit.dense_rank})")
    if hit.evidence_sentences:
        print(f"  Evidence [{hit.evidence_sentences[0].score:.3f}]: {hit.evidence_sentences[0].text}")

# Or run single-model Dense Hybrid Representation (castorini/dhr)
dhr_response = engine.search(
    "Vitamin D supplementation prevents heart attack.",
    mode="dhr",
    dhr_lamb=1.0,
    top_k=5,
)
for hit in dhr_response.hits:
    print(f"#{hit.rank} doc={hit.doc_id} DHR={hit.score:.4f} (lex={hit.dhr_lexical_score:.3f}, sem={hit.dhr_semantic_score:.3f})")
```

---

## Configuration & Verification

### Key Configuration Files
- [`configs/locked.yaml`](configs/locked.yaml): Production-locked hyperparameters (`bm25`: `k1=0.9`, `b=0.75`, `remove_stopwords=true`, `keep_negations=true`; `dense`: `BAAI/bge-small-en-v1.5`, `index_type=flat`, `dim=384`; `dhr`: `jacklin/DeLADE-CLS-P`, `variant=delade`, `lamb=1.0`, `gip_rerank_k=1000`; `rrf`: `k=20`, `w_bm25=0.3`, `w_dense=0.7`, `fusion_depth=100`; `evidence`: `alpha=0.7`, `top_sentences=1`).
- [`configs/default.yaml`](configs/default.yaml): Full default configuration including `dhr` model specifications (`jacklin/DeLADE-CLS-P` with `variant: "delade"`, `lex_dim: 768`, `sem_dim: 128`, `gip_rerank_k: 1000`; `jacklin/DistilBERT-AGG` with `variant: "agg"`, `lex_dim: 640`, `sem_dim: 128`).

### Automated Test Suite

All core modules, DHR components, SHA-256 index caching, IR metric parity, XSS-safe evidence highlighting, and the headless Streamlit UI are verified offline via `pytest`:

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

Latest verification run: **19 passed across 8 test modules** (`test_dense_and_faiss.py`, `test_dhr.py`, `test_evidence_extractor.py`, `test_metrics.py`, `test_pipeline_integration.py`, `test_preprocessing_and_bm25.py`, `test_rrf.py`, `test_streamlit_app.py`).

---

## References

1. **Lin, S.-C., & Lin, J. (2023).** *A Dense Representation Framework for Lexical and Semantic Matching.* ACM Transactions on Information Systems (TOIS), 41(4), Article 89, 1–29. DOI: [`10.1145/3582426`](https://doi.org/10.1145/3582426) (`arXiv:2206.09912`, [`castorini/dhr`](https://github.com/castorini/dhr)).
2. **Wadden, D., Lin, S., Lo, K., Wang, L. L., van Zuylen, M., Cohan, A., & Hajishirzi, H. (2020).** *Fact or Fiction: Verifying Scientific Claims.* EMNLP 2020, 7534–7550.
3. **Thakur, N., Reimers, N., Rücklé, A., Srivastava, A., & Gurevych, I. (2021).** *BEIR: A Heterogeneous Benchmark for Zero-shot Evaluation of Information Retrieval Models.* NeurIPS Datasets and Benchmarks.
4. **Cormack, G. V., Clarke, C. L. A., & Buettcher, S. (2009).** *Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods.* ACM SIGIR 2009, 758–759.
5. **Robertson, S., & Zaragoza, H. (2009).** *The Probabilistic Relevance Framework: BM25 and Beyond.* Foundations and Trends in Information Retrieval, 3(4), 333–389.
6. **Xiao, S., Liu, Z., Zhang, P., & Muennighoff, N. (2023).** *C-Pack: Packaged Resources To Advance General Chinese Embedding (BGE-small-en-v1.5).* `arXiv:2309.07597`.
7. **Johnson, J., Douze, M., & Jégou, H. (2021).** *Billion-Scale Similarity Search with GPUs (FAISS).* IEEE Transactions on Big Data, 7(3), 535–547.

---

## License

Released under the **[MIT License](LICENSE)**.

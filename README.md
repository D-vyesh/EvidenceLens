# EvidenceLens: Hybrid Evidence Retrieval for Scientific Claims

[![Information Retrieval](https://img.shields.io/badge/Course-IT550_IR-blue.svg)](#)
[![Benchmark](https://img.shields.io/badge/Benchmark-SciFact_%7C_BEIR-green.svg)](#)
[![Python](https://img.shields.io/badge/Python-3.9%2B-brightgreen.svg)](#)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](#)

> **EvidenceLens** is a scientific information retrieval system designed to bridge the vocabulary gap between user-formulated claims and technical research literature by combining sparse keyword retrieval (BM25) and dense semantic vector search with Reciprocal Rank Fusion (RRF).

---

## 📌 Problem & Motivation

Scientific literature and general user queries frequently describe identical concepts with vastly differing terminology:
- **User Claim / Query:** *"heart attack prevention"*
- **Scientific Literature:** *"myocardial infarction risk reduction"*

Keyword-only approaches (like traditional BM25) struggle with synonyms, paraphrasing, and semantic context, while purely dense embedding approaches may miss exact scientific terms, gene names, chemical compounds, and rare keywords.

**EvidenceLens** solves this by implementing a **hybrid multi-stage retrieval architecture**:
1. **Literature Evidence Retrieval:** Given an input claim, rank research-paper abstracts from the corpus.
2. **Evidence Candidate Extraction:** Surface the most salient candidate sentences within the top-ranked abstracts.

*(Note: Scope focuses on evidence retrieval and candidate ranking rather than truth/falsity classification).*

---

## 🏗️ System Architecture

```mermaid
flowchart TD
    Claim["Scientific Claim Query"] --> BM25["Sparse Retrieval (BM25)"]
    Claim --> Dense["Dense Retrieval (SentenceTransformers + FAISS)"]
    
    Corpus[("SciFact / BEIR Corpus")] --> BM25
    Corpus --> Dense
    
    BM25 -->|"Ranked List 1"| RRF["Reciprocal Rank Fusion (RRF)"]
    Dense -->|"Ranked List 2"| RRF
    
    RRF --> TopAbstracts["Top-k Relevant Abstracts"]
    TopAbstracts --> SnippetExtractor["Candidate Evidence Sentence Extraction"]
    SnippetExtractor --> UI["Interactive Search Interface (Streamlit)"]
```

### Retrieval Components
- **BM25 Sparse Retrieval:** Ranks documents using term frequency, inverse document frequency (IDF), rare scientific terms, and document length normalization.
- **Dense Semantic Retrieval:** Computes dense vector representations of claims and abstracts using pretrained bi-encoders (`SentenceTransformers`) indexed with **FAISS**.
- **Reciprocal Rank Fusion (RRF):** Combines rank positions from BM25 and dense retrieval robustly without requiring calibrated raw score normalization:
  $$RRF\_Score(d) = \sum_{m \in M} \frac{1}{k + r_m(d)}$$
  *(where $r_m(d)$ is the rank of document $d$ in system $m$, and $k$ is a smoothing constant, typically $60$).*

---

## 📚 Interactive Curriculum (Jupyter Notebooks)

All lessons are provided as fully interactive Jupyter notebooks in the [`notebooks/`](./notebooks) directory. Every notebook includes:
- **Core Concept Lectures:** Theoretical intuition and KaTeX mathematical formulations.
- **Runnable Code Demonstrations:** Real scientific claim/abstract retrieval examples.
- **Problem-Solving Exercise Cells:** Hands-on tasks where you implement the key algorithmic step yourself (`### YOUR CODE HERE ###`).
- **Target Output Specifications:** Exact numerical and text outputs for you to match.
- **Automated Self-Verification Cells:** Pre-built test assertions that validate your solution instantly.

| # | Notebook | Focus Area | Exercise / Target Task |
|---|----------|------------|------------------------|
| **01** | [`01_text_preprocessing_basics.ipynb`](./notebooks/01_text_preprocessing_basics.ipynb) | Text Normalization & Vocabulary Gap | Custom Scientific Preprocessor & Jaccard Overlap Retriever |
| **02** | [`02_tfidf_vector_space_model.ipynb`](./notebooks/02_tfidf_vector_space_model.ipynb) | TF-IDF & Vector Space Model | Sublinear TF-IDF (`1 + ln(tf)`) & Cosine Search Engine |
| **03** | [`03_bm25_retrieval_from_scratch.ipynb`](./notebooks/03_bm25_retrieval_from_scratch.ipynb) | Okapi BM25 & Saturation | Parameter Analysis ($k_1$, $b$) with Document Length Penalties |
| **04** | [`04_word_embeddings_and_semantic_spaces.ipynb`](./notebooks/04_word_embeddings_and_semantic_spaces.ipynb) | Dense Semantic Geometry | IDF-Weighted Centroid Document Vectors & Cosine Search |
| **05** | [`05_sentence_transformers_and_dense_retrieval.ipynb`](./notebooks/05_sentence_transformers_and_dense_retrieval.ipynb) | SBERT Bi-Encoders | Full Dense Retriever & Cosine Ranking Pipeline |
| **06** | [`06_vector_search_with_faiss.ipynb`](./notebooks/06_vector_search_with_faiss.ipynb) | Exact vs Approximate Search | IVF Index Clustering, `nprobe` Tuning & Recall@K Evaluator |
| **07** | [`07_hybrid_search_and_rrf.ipynb`](./notebooks/07_hybrid_search_and_rrf.ipynb) | Reciprocal Rank Fusion | Weighted RRF Fusion Engine combining BM25 & Dense lists |
| **08** | [`08_ir_evaluation_metrics.ipynb`](./notebooks/08_ir_evaluation_metrics.ipynb) | IR Benchmarking | nDCG@K, Recall@K, and MRR@K Calculator from Scratch |
| **09** | [`09_scifact_dataset_and_beir.ipynb`](./notebooks/09_scifact_dataset_and_beir.ipynb) | SciFact & BEIR Format | Corpus Parser, Sentence Extraction & Qrels Coverage Checker |
| **10** | [`10_dense_hybrid_representations_dhr.ipynb`](./notebooks/10_dense_hybrid_representations_dhr.ipynb) | Dense Hybrid Representations ([`castorini/dhr`](https://github.com/castorini/dhr), `10.1145/3582426`) | Strided Lexical `densify`, Collision-Free GIP & `[CLS]` Fusion |
| **11** | [`11_evidence_sentence_extraction.ipynb`](./notebooks/11_evidence_sentence_extraction.ipynb) | Rationale Extraction (Slide 3) | Fine-Grained Sentence Scorer & HTML Snippet Highlighter |
| **12** | [`12_end_to_end_evidencelens_pipeline_and_ui.ipynb`](./notebooks/12_end_to_end_evidencelens_pipeline_and_ui.ipynb) | End-to-End System | Complete `EvidenceLensEngine` Integration & Streamlit UI Formatter |

---

## 📊 Evaluation & Benchmarking

The system is evaluated against gold-standard scientific IR benchmarks:
- **Datasets:** [SciFact](https://github.com/allenai/scifact) (Wadden et al., EMNLP 2020) and [BEIR](https://github.com/beir-cellar/beir) (`5,183` abstracts; `809` validation queries on `train`; `300` held-out queries on `test`).
- **Validation-First Protocol:** Hyperparameters and candidate dense encoders (`all-MiniLM-L6-v2` vs `BAAI/bge-small-en-v1.5`) were selected strictly on the `train` split, locked in [`configs/locked.yaml`](./configs/locked.yaml), and evaluated once on the held-out `test` split.

### Held-Out Test Split Results (`test`, 300 Claims)

| Method | nDCG@10 | Recall@10 | MRR@10 | nDCG@5 | Recall@20 | Mean Latency (ms/q) |
|---|---:|---:|---:|---:|---:|---:|
| BM25 (`k1=0.9`, `b=0.75`) | 0.6663 | 0.7841 | 0.6357 | 0.6463 | 0.8226 | 34.05 |
| Dense (`BAAI/bge-small-en-v1.5`) | 0.7057 | 0.8296 | 0.6725 | 0.6823 | 0.8763 | 56.10 |
| **Hybrid RRF** (`k=20`, `w_bm25=0.3`, `w_dense=0.7`) | **0.7211** | **0.8612** | **0.6837** | **0.6914** | **0.9009** | 90.85 |

*(Full reproducibility outputs are saved in [`reports/validation_results.json`](./reports/validation_results.json), [`reports/test_evaluation.json`](./reports/test_evaluation.json), and [`reports/evaluation_summary.md`](./reports/evaluation_summary.md)).*

---

## 🛠️ Tech Stack

- **Core Language:** Python 3.9+
- **Sparse Search:** `rank-bm25`
- **Dense Embeddings & Vector Index:** `SentenceTransformers` (`BAAI/bge-small-en-v1.5`, `all-MiniLM-L6-v2`), `FAISS` (`IndexFlatIP` / `IndexIVFFlat`)
- **Data & Evaluation:** `beir`, `pytrec_eval-terrier`, `pytest`
- **Web UI:** `Streamlit`

---

## ⚡ Quickstart & Reproducibility

```powershell
# 1. Create virtual environment (reusing installed ML packages) and install Streamlit + package
python -m venv .venv --system-site-packages
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install --no-deps -e .

# 2. Run offline unit and integration tests
.\.venv\Scripts\python.exe -m pytest -v

# 3. Download BEIR SciFact and pre-build FAISS dense indexes
.\.venv\Scripts\python.exe scripts\download_data.py
.\.venv\Scripts\python.exe scripts\build_indexes.py

# 4. Select settings on validation split and run locked held-out test evaluation
.\.venv\Scripts\python.exe scripts\run_validation.py
.\.venv\Scripts\python.exe scripts\run_evaluation.py

# 5. Launch the interactive Streamlit web UI
.\.venv\Scripts\streamlit.exe run app\streamlit_app.py
```

---

## 🚀 Roadmap

- [x] Problem formulation and system design
- [x] SciFact corpus ingestion and BM25 baseline implementation
- [x] Pretrained bi-encoder dense embedding pipeline & FAISS indexing
- [x] Reciprocal Rank Fusion (RRF) hybrid ranking & ablation evaluation
- [x] Evidence sentence snippet extractor
- [x] Streamlit web UI demo and reproducibility package

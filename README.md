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

## 📊 Evaluation & Benchmarking

The system is evaluated against gold-standard scientific IR benchmarks:
- **Datasets:** [SciFact](https://github.com/allenai/scifact) (Wadden et al., EMNLP 2020) and [BEIR](https://github.com/beir-cellar/beir).
- **Core Metrics:**
  - **nDCG@10:** Measures overall ranking quality and position-weighted relevance.
  - **Recall@10:** Evaluates evidence coverage within top results.
  - **MRR@10 (Mean Reciprocal Rank):** Measures how rapidly the first relevant paper is surfaced.

---

## 🛠️ Tech Stack

- **Core Language:** Python 3.9+
- **Sparse Search:** `rank-bm25`
- **Dense Embeddings & Vector Index:** `SentenceTransformers`, `FAISS`
- **Data & Evaluation:** `datasets`, `scikit-learn`, `BEIR / SciFact`
- **Web UI:** `Streamlit`

---

## 🚀 Roadmap

- [x] Problem formulation and system design
- [ ] SciFact corpus ingestion and BM25 baseline implementation
- [ ] Pretrained bi-encoder dense embedding pipeline & FAISS indexing
- [ ] Reciprocal Rank Fusion (RRF) hybrid ranking & ablation evaluation
- [ ] Evidence sentence snippet extractor
- [ ] Streamlit web UI demo and reproducibility package

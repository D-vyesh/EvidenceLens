# EvidenceLens Benchmark Evaluation Summary

- **Dataset:** BEIR SciFact (`test` split, 5183 abstracts, 300 queries)
- **Locked BM25 Config:** `k1=0.9`, `b=0.75`, `remove_stopwords=True`
- **Locked Dense Model:** `BAAI/bge-small-en-v1.5` (`flat`)
- **Locked DHR Model (`10.1145/3582426`):** `jacklin/DeLADE-CLS-P` (`variant=delade`, `lamb=1.0`, `gip_rerank_k=1000`)
- **Locked RRF Config:** `k=20`, `w_bm25=0.3`, `w_dense=0.7`, `fusion_depth=100`

## Retrieval Method Comparison (Held-Out Test Split)

| Method | nDCG@10 | Recall@10 | MRR@10 | nDCG@5 | Recall@20 | Mean Latency (ms/q) |
|---|---:|---:|---:|---:|---:|---:|
| BM25 (Okapi) | 0.6663 | 0.7841 | 0.6357 | 0.6463 | 0.8226 | 25.59 |
| Dense (BAAI/bge-small-en-v1.5) | 0.7057 | 0.8296 | 0.6725 | 0.6823 | 0.8763 | 39.89 |
| DHR (jacklin/DeLADE-CLS-P · 10.1145/3582426) | 0.7036 | 0.8238 | 0.6748 | 0.6815 | 0.8630 | 71.40 |
| Hybrid RRF (BM25 + Dense) | 0.7211 | 0.8612 | 0.6837 | 0.6914 | 0.9009 | 65.92 |

## Paired Per-Query Analysis (nDCG@10)

- **hybrid_vs_bm25:** {'wins': 84, 'ties': 174, 'losses': 42}
- **hybrid_vs_dense:** {'wins': 45, 'ties': 224, 'losses': 31}
- **dhr_vs_bm25:** {'wins': 71, 'ties': 185, 'losses': 44}
- **hybrid_vs_dhr:** {'wins': 58, 'ties': 199, 'losses': 43}

## Illustrative Claims Where Hybrid RRF Improves Over Single Rankers

- **Claim (`1245`):** The one-child policy has been successful in lowering population growth.  
  Relevant paper: *Perinatal mortality in rural China: retrospective cohort study.* | BM25 nDCG@10=`0.3869`, Dense=`0.6309`, Hybrid=`1.0`
- **Claim (`75`):** Active H. pylori urease has a polymeric structure that compromises two subunits, UreA and UreB.  
  Relevant paper: *Structure of the proton-gated urea channel from the gastric pathogen Helicobacter pylori* | BM25 nDCG@10=`0.6309`, Dense=`0.6309`, Hybrid=`1.0`
- **Claim (`821`):** N-terminal cleavage reduces success identifying transcription start sites.  
  Relevant paper: *Identification and Functional Characterization of N-Terminally Acetylated Proteins in Drosophila melanogaster* | BM25 nDCG@10=`0.0`, Dense=`0.0`, Hybrid=`0.3333`
- **Claim (`820`):** N-terminal cleavage increases success identifying transcription start sites.  
  Relevant paper: *Identification and Functional Characterization of N-Terminally Acetylated Proteins in Drosophila melanogaster* | BM25 nDCG@10=`0.0`, Dense=`0.0`, Hybrid=`0.3155`
- **Claim (`1316`):** Transferred UCB T cells acquire a memory-like phenotype in recipients.  
  Relevant paper: *Quantitative assessment of T-cell repertoire recovery after hematopoietic stem cell transplantation* | BM25 nDCG@10=`0.0`, Dense=`0.0`, Hybrid=`0.301`

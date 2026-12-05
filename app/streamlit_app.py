"""Streamlit web application for EvidenceLens hybrid scientific evidence retrieval."""

from __future__ import annotations

import html
import json
from pathlib import Path
import sys
from typing import Any

import pandas as pd
import streamlit as st

# Ensure src/ is importable when launched directly via `streamlit run app/streamlit_app.py`.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from evidencelens.config import AppConfig, load_config, resolve_path  # noqa: E402
from evidencelens.pipeline import EvidenceLensEngine, RetrievalMode  # noqa: E402

PRESET_CLAIMS = [
    "Vitamin D supplementation prevents heart attack.",
    "The one-child policy has been successful in lowering population growth.",
    "Active H. pylori urease has a polymeric structure that compromises two subunits, UreA and UreB.",
]

MODE_MAP: dict[str, RetrievalMode] = {
    "Hybrid (BM25 + Dense RRF)": "hybrid",
    "DHR (castorini/dhr · 10.1145/3582426)": "dhr",
    "BM25 (Sparse Lexical)": "bm25",
    "Dense (Semantic + FAISS)": "dense",
}

CUSTOM_CSS = """
<style>
.ev-card {
    border: 1px solid rgba(128, 128, 128, 0.25);
    border-radius: 10px;
    padding: 1rem 1.15rem;
    margin-bottom: 1rem;
    background-color: rgba(248, 250, 252, 0.04);
}
.ev-title {
    font-size: 1.08rem;
    font-weight: 600;
    margin-bottom: 0.35rem;
}
.ev-meta {
    display: flex;
    flex-wrap: wrap;
    gap: 0.45rem;
    margin-bottom: 0.65rem;
    font-size: 0.82rem;
}
.ev-pill {
    display: inline-block;
    padding: 0.15rem 0.55rem;
    border-radius: 999px;
    border: 1px solid rgba(128, 128, 128, 0.35);
    background-color: rgba(100, 116, 139, 0.12);
}
.ev-evidence-box {
    border-left: 4px solid #2563eb;
    background-color: rgba(37, 99, 235, 0.08);
    padding: 0.65rem 0.9rem;
    border-radius: 0 8px 8px 0;
    margin-bottom: 0.5rem;
    line-height: 1.55;
}
mark.ev-mark {
    background-color: #fde047;
    color: #111827;
    padding: 0.05rem 0.22rem;
    border-radius: 4px;
    font-weight: 600;
}
</style>
"""


def _active_config_path() -> Path:
    locked = PROJECT_ROOT / "configs" / "locked.yaml"
    return locked if locked.exists() else PROJECT_ROOT / "configs" / "default.yaml"


@st.cache_resource(show_spinner="Loading SciFact corpus, BM25 index, and FAISS dense index...")
def load_engine(config_path_str: str) -> EvidenceLensEngine:
    engine = EvidenceLensEngine.from_config(config_path_str)
    engine.warmup(include_dhr=False)
    return engine


def _load_json_if_exists(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _render_search_hit(hit) -> None:
    title_safe = html.escape(hit.title or "Untitled Abstract", quote=False)
    doc_id_safe = html.escape(hit.doc_id, quote=False)

    pills = [f'<span class="ev-pill"><strong>Doc ID:</strong> {doc_id_safe}</span>']
    if hit.mode == "dhr":
        pills.append(f'<span class="ev-pill"><strong>DHR Score:</strong> {hit.score:.4f}</span>')
        if hit.dhr_lexical_score is not None:
            pills.append(
                f'<span class="ev-pill"><strong>DHR Lexical:</strong> {hit.dhr_lexical_score:.4f}</span>'
            )
        if hit.dhr_semantic_score is not None:
            pills.append(
                f'<span class="ev-pill"><strong>DHR Semantic [CLS]:</strong> {hit.dhr_semantic_score:.4f}</span>'
            )
    else:
        if hit.rrf_score is not None:
            pills.append(f'<span class="ev-pill"><strong>RRF:</strong> {hit.rrf_score:.5f}</span>')
        bm25_text = f"#{hit.bm25_rank} ({hit.bm25_score:.2f})" if hit.bm25_rank else "—"
        dense_text = f"#{hit.dense_rank} ({hit.dense_score:.3f})" if hit.dense_rank else "—"
        pills.append(f'<span class="ev-pill"><strong>BM25 Rank:</strong> {bm25_text}</span>')
        pills.append(f'<span class="ev-pill"><strong>Dense Rank:</strong> {dense_text}</span>')

    evidence_block = ""
    best_idx = None
    if hit.evidence_sentences:
        ev = hit.evidence_sentences[0]
        best_idx = ev.index
        evidence_block = (
            '<div class="ev-evidence-box">'
            f'<div style="font-size:0.78rem;opacity:0.8;margin-bottom:0.25rem;">'
            f'<strong>Candidate Evidence Sentence</strong> (Sent #{ev.index + 1} · '
            f'Score {ev.score:.3f} | Sem {ev.semantic_score:.3f} | Lex {ev.lexical_score:.3f})'
            '</div>'
            f'<div>{ev.highlighted_html}</div>'
            '</div>'
        )

    card_html = (
        '<div class="ev-card">'
        f'<div class="ev-title">#{hit.rank} &nbsp; {title_safe}</div>'
        f'<div class="ev-meta">{"".join(pills)}</div>'
        f"{evidence_block}"
        "</div>"
    )
    st.markdown(card_html, unsafe_allow_html=True)

    with st.expander(f"View full abstract ({len(hit.all_sentences)} sentences)"):
        for idx, sent in enumerate(hit.all_sentences):
            if idx == best_idx:
                st.markdown(f"**[{idx + 1}]** :blue[{sent}]")
            else:
                st.markdown(f"[{idx + 1}] {sent}")


def _render_search_tab(engine: EvidenceLensEngine, cfg: AppConfig, test_report: dict[str, Any] | None) -> None:
    st.info(
        "**v1 Scope:** EvidenceLens ranks scientific research abstracts and highlights candidate "
        "evidence sentences. It does not classify claims as True or False.",
        icon="🔬",
    )

    if "claim_input" not in st.session_state:
        st.session_state.claim_input = PRESET_CLAIMS[0]

    presets = list(PRESET_CLAIMS)
    if test_report and test_report.get("qualitative_examples"):
        for ex in test_report["qualitative_examples"][:2]:
            claim_txt = str(ex.get("claim", "")).strip()
            if claim_txt and claim_txt not in presets:
                presets.append(claim_txt)

    st.caption("Try an example scientific claim:")
    cols = st.columns(min(len(presets), 3))
    for i, preset in enumerate(presets[:3]):
        label = preset if len(preset) <= 52 else preset[:49] + "..."
        if cols[i].button(label, key=f"preset_{i}", width="stretch"):
            st.session_state.claim_input = preset

    with st.sidebar:
        st.header("Retrieval Settings")
        mode_label = st.radio("Retrieval Mode", list(MODE_MAP.keys()), index=0)
        mode = MODE_MAP[mode_label]
        top_k = st.slider("Top-K Abstracts", min_value=1, max_value=20, value=5)

        with st.expander("Advanced Hybrid, DHR & Evidence Weights"):
            rrf_k = st.slider("RRF Constant (k)", min_value=1, max_value=100, value=int(cfg.rrf.k))
            w_bm25 = st.slider("BM25 Weight", min_value=0.0, max_value=2.0, value=float(cfg.rrf.w_bm25), step=0.1)
            w_dense = st.slider("Dense Weight", min_value=0.0, max_value=2.0, value=float(cfg.rrf.w_dense), step=0.1)
            dhr_lamb = st.slider(
                "DHR Semantic Weight (λ)",
                min_value=0.0,
                max_value=2.0,
                value=float(cfg.dhr.lamb),
                step=0.1,
            )
            ev_alpha = st.slider(
                "Evidence Semantic α",
                min_value=0.0,
                max_value=1.0,
                value=float(cfg.evidence.alpha),
                step=0.05,
            )

    with st.form("claim_search_form", clear_on_submit=False):
        q_col, btn_col = st.columns([5, 1])
        q_col.text_input(
            "Enter a scientific claim",
            key="claim_input",
            placeholder="e.g., Vitamin D reduces myocardial infarction risk",
            label_visibility="collapsed",
        )
        btn_col.form_submit_button("Search", type="primary", width="stretch")

    active_claim = st.session_state.claim_input.strip()
    if not active_claim:
        st.warning("Enter a scientific claim above to retrieve candidate evidence.")
        return

    if mode == "dhr" and engine.dhr is None:
        st.warning("DHR retriever is disabled in the active configuration.")
        return

    response = engine.search(
        active_claim,
        mode=mode,
        top_k=top_k,
        rrf_k=rrf_k,
        w_bm25=w_bm25,
        w_dense=w_dense,
        dhr_lamb=dhr_lamb,
        evidence_alpha=ev_alpha,
        extract_evidence=True,
    )

    active_model_label = (
        cfg.dhr.active_model.model_name.split("/")[-1]
        if mode == "dhr"
        else cfg.dense.active_model.model_name.split("/")[-1]
    )
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Results", f"{len(response.hits)} / {len(engine.corpus):,}")
    m2.metric("Stage 1 Retrieval", f"{response.retrieval_ms:.1f} ms")
    m3.metric("Stage 2 Evidence", f"{response.evidence_ms:.1f} ms")
    m4.metric("DHR Model" if mode == "dhr" else "Dense Model", active_model_label)

    if not response.hits:
        st.warning("No matching abstracts found for this query.")
        return

    for hit in response.hits:
        _render_search_hit(hit)


def _render_benchmark_tab(
    val_report: dict[str, Any] | None,
    test_report: dict[str, Any] | None,
) -> None:
    if test_report is None:
        st.warning(
            "No held-out evaluation report found at `reports/test_evaluation.json`. "
            "Run `python scripts/run_validation.py` and `python scripts/run_evaluation.py` first."
        )
        return

    methods = test_report["methods"]
    by_name = {m["name"]: m for m in methods}
    hybrid = by_name.get("Hybrid RRF (BM25 + Dense)", methods[-1])
    bm25 = by_name.get("BM25 (Okapi)", methods[0])

    st.subheader(
        f"Held-Out BEIR SciFact `{test_report['dataset_split']}` Evaluation "
        f"({test_report['num_queries']} claims · {test_report['num_corpus_docs']:,} abstracts)"
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        "Hybrid nDCG@10",
        f"{hybrid['metrics']['ndcg@10']:.4f}",
        delta=f"{hybrid['metrics']['ndcg@10'] - bm25['metrics']['ndcg@10']:+.4f} vs BM25",
    )
    c2.metric(
        "Hybrid Recall@10",
        f"{hybrid['metrics']['recall@10']:.4f}",
        delta=f"{hybrid['metrics']['recall@10'] - bm25['metrics']['recall@10']:+.4f} vs BM25",
    )
    c3.metric(
        "Hybrid MRR@10",
        f"{hybrid['metrics']['mrr@10']:.4f}",
        delta=f"{hybrid['metrics']['mrr@10'] - bm25['metrics']['mrr@10']:+.4f} vs BM25",
    )
    c4.metric("Hybrid Mean Latency", f"{hybrid['mean_latency_ms']:.1f} ms/q")

    rows = []
    for row in methods:
        m = row["metrics"]
        rows.append(
            {
                "Method": row["name"],
                "nDCG@10": m["ndcg@10"],
                "Recall@10": m["recall@10"],
                "MRR@10": m["mrr@10"],
                "nDCG@5": m["ndcg@5"],
                "Recall@20": m["recall@20"],
                "Mean Latency (ms/q)": row["mean_latency_ms"],
            }
        )
    df = pd.DataFrame(rows)
    st.dataframe(df, width="stretch", hide_index=True)

    chart_df = df.set_index("Method")[["nDCG@10", "Recall@10", "MRR@10"]]
    st.bar_chart(chart_df)

    col_left, col_right = st.columns(2)
    with col_left:
        st.markdown("**Paired Query Comparison (nDCG@10)**")
        st.json(test_report["paired"])
    with col_right:
        st.markdown("**Locked Configuration**")
        st.json(test_report["locked_config"])

    if val_report:
        st.subheader("Validation Split Encoder Comparison (`train` split)")
        val_rows = [
            {
                "Model Key": d["model_key"],
                "Model Name": d["model_name"],
                "nDCG@10": d["metrics"]["ndcg@10"],
                "Recall@10": d["metrics"]["recall@10"],
                "MRR@10": d["metrics"]["mrr@10"],
                "Latency (ms/q)": d["mean_latency_ms"],
            }
            for d in val_report.get("dense_trials", [])
        ]
        if val_rows:
            st.dataframe(pd.DataFrame(val_rows), width="stretch", hide_index=True)

        dhr_rows = [
            {
                "Model Key": d["model_key"],
                "Model Name": d["model_name"],
                "Variant": d["variant"],
                "λ": d["lamb"],
                "nDCG@10": d["metrics"]["ndcg@10"],
                "Recall@10": d["metrics"]["recall@10"],
                "MRR@10": d["metrics"]["mrr@10"],
            }
            for d in val_report.get("dhr_trials", [])
        ]
        if dhr_rows:
            st.caption("castorini/dhr (10.1145/3582426) Validation Sweep")
            st.dataframe(pd.DataFrame(dhr_rows), width="stretch", hide_index=True)


def main() -> None:
    st.set_page_config(
        page_title="EvidenceLens — Scientific Evidence Retrieval",
        page_icon="🔬",
        layout="wide",
    )
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    st.title("🔬 EvidenceLens")
    st.caption(
        "Hybrid Evidence Retrieval for Scientific Claims (BM25 + SentenceTransformers/FAISS + RRF)"
    )

    cfg_path = _active_config_path()
    cfg = load_config(cfg_path)
    reports_dir = resolve_path(cfg.evaluation.reports_dir)
    val_report = _load_json_if_exists(reports_dir / "validation_results.json")
    test_report = _load_json_if_exists(reports_dir / "test_evaluation.json")

    try:
        engine = load_engine(str(cfg_path))
    except Exception as exc:
        st.error(f"Failed to initialize EvidenceLensEngine: {exc}")
        st.info(
            "Ensure SciFact data and indexes are built via:\n"
            "`python scripts/download_data.py` and `python scripts/build_indexes.py`"
        )
        st.stop()

    tab_search, tab_bench = st.tabs(["🔍 Evidence Search", "📊 Benchmark & Ablation"])
    with tab_search:
        _render_search_tab(engine, cfg, test_report)
    with tab_bench:
        _render_benchmark_tab(val_report, test_report)


if __name__ == "__main__":
    main()

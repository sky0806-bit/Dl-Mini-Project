"""Streamlit interface for the local semantic document search engine."""
import time

import pandas as pd
import plotly.express as px
import streamlit as st

from config.settings import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_TOP_K,
    INDEX_PATH,
    METADATA_PATH,
    MODEL_NAME,
    ensure_directories,
)
from src.database import document_inventory
from src.document_loader import extract_document
from src.embeddings import EmbeddingService
from src.evaluation import evaluate, sample_dataset
from src.semantic_search import SemanticSearchEngine
from src.vector_store import VectorStore

st.set_page_config(page_title="Semantic Search", page_icon="S", layout="wide")
st.markdown(
    """
    <style>
      :root { --ink:#17212b; --muted:#657487; --line:#e6ebf0; --brand:#3867f4; --mint:#dff6ee; }
      .stApp { background:radial-gradient(ellipse at 78% 0%,#eaf2ff 0,transparent 34%),#f6f8fc; color:var(--ink); }
      .block-container { max-width:1300px; padding-top:1.5rem; padding-bottom:4rem; }
      html, body, [class*="css"] { font-family:Inter,'Segoe UI',sans-serif; }
      h1,h2,h3 { font-family:Inter,'Segoe UI',sans-serif; letter-spacing:-.035em; color:var(--ink); }
      h1 { font-size:2.2rem !important; font-weight:800 !important; }
      [data-testid="stSidebar"] { background:#101827; border-right:1px solid #202b3b; }
      [data-testid="stSidebar"] * { color:#e9effa; }
      [data-testid="stSidebar"] [data-testid="stRadio"] label { border-radius:10px; padding:7px 9px; transition:background .15s ease; }
      [data-testid="stSidebar"] [data-testid="stRadio"] label:hover { background:#1d2a3d; }
      [data-testid="stSidebar"] h1 { font-size:1.15rem !important; }
      [data-testid="stMetric"] { background:#fff; padding:18px 20px; border:1px solid var(--line); border-radius:16px; box-shadow:0 4px 18px #243b5310; }
      [data-testid="stMetricLabel"] { color:var(--muted); font-weight:600; }
      [data-testid="stMetricValue"] { color:var(--ink); font-family:Inter,'Segoe UI',sans-serif; font-weight:800; }
      .hero { position:relative; overflow:hidden; display:flex; align-items:center; gap:22px; padding:27px 30px; margin:4px 0 28px; border:1px solid #263850; border-radius:22px; background:radial-gradient(circle at 85% 25%,#254879 0,transparent 28%),linear-gradient(115deg,#101b2d,#17283d 68%,#163a3b); box-shadow:0 16px 38px #10233b22; }
      .hero-icon { width:64px; height:64px; flex:none; }
      .hero-kicker { color:#8db7ff; font-size:.76rem; font-weight:700; letter-spacing:.12em; text-transform:uppercase; margin-bottom:5px; }
      .hero-title { color:#f5f8ff; font:800 1.65rem Inter,'Segoe UI',sans-serif; letter-spacing:-.04em; }
      .hero-copy { color:#b5c4d8; margin-top:5px; font-size:.96rem; }
      .eyebrow { color:#3867f4; font-size:.75rem; font-weight:700; letter-spacing:.1em; text-transform:uppercase; }
      .source-line { color:#657487; font-size:.87rem; }
      .score-pill { color:#2455df; background:#edf3ff; border-radius:99px; padding:5px 10px; font-weight:700; font-size:.82rem; }
      .step-grid { display:grid; grid-template-columns:repeat(5,1fr); gap:10px; margin:12px 0 26px; }
      .step-card { background:#fff; border:1px solid var(--line); border-radius:13px; padding:13px 14px; box-shadow:0 3px 14px #243b5308; }
      .step-no { color:#3867f4; font-size:.7rem; font-weight:800; letter-spacing:.1em; }
      .step-label { color:#243246; font-size:.85rem; font-weight:700; margin-top:3px; }
      .step-sub { color:#718096; font-size:.72rem; margin-top:2px; }
      .tiny-label { color:#728095; font-size:.78rem; }
      div.stButton > button[kind="primary"] { border-radius:10px; font-weight:700; }
      [data-testid="stExpander"] { border-color:var(--line); border-radius:14px; background:#fff; }
      hr { border-color:var(--line); }
    </style>
    <div class="hero">
      <svg class="hero-icon" viewBox="0 0 64 64" role="img" aria-label="Semantic search icon" xmlns="http://www.w3.org/2000/svg">
        <defs><linearGradient id="g" x1="0" y1="0" x2="1" y2="1"><stop stop-color="#5784ff"/><stop offset="1" stop-color="#25c79b"/></linearGradient></defs>
        <rect x="2" y="2" width="60" height="60" rx="19" fill="url(#g)"/>
        <circle cx="28" cy="27" r="12" fill="none" stroke="white" stroke-width="4"/>
        <path d="m37 36 10 10" stroke="white" stroke-width="4" stroke-linecap="round"/>
        <circle cx="24" cy="25" r="2" fill="#c7fff0"/><circle cx="32" cy="29" r="2" fill="#c7fff0"/>
        <path d="M24 25 32 29" stroke="#c7fff0" stroke-width="1.5"/>
      </svg>
      <div><div class="hero-kicker">Your local knowledge base</div>
        <div class="hero-title">Search by meaning, find the source.</div>
        <div class="hero-copy">Ask naturally. Explore ranked passages from your own documents.</div>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading the local embedding model (first run may download it)…")
def load_embedder():
    return EmbeddingService.from_pretrained(MODEL_NAME)


def get_engine():
    ensure_directories()
    embedder = load_embedder()
    store = VectorStore(INDEX_PATH, METADATA_PATH, embedder.dimension)
    return SemanticSearchEngine(store, embedder, DEFAULT_CHUNK_SIZE, DEFAULT_CHUNK_OVERLAP)


try:
    engine = get_engine()
except Exception as exc:
    st.error(f"Could not initialize the search engine: {exc}")
    st.info("Install dependencies with `pip install -r requirements.txt`. The first launch needs internet access to download the model; later runs use the local cache.")
    st.stop()

records = engine.store.records
documents = document_inventory(records)
if "search_history" not in st.session_state:
    st.session_state.search_history = []
if "search_count" not in st.session_state:
    st.session_state.search_count = 0

st.sidebar.markdown(
    """<div style="padding:12px 3px 20px">
      <div style="display:flex;align-items:center;gap:10px">
        <svg width="34" height="34" viewBox="0 0 40 40" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
          <rect width="40" height="40" rx="12" fill="#3867f4"/><circle cx="17" cy="17" r="8" fill="none" stroke="white" stroke-width="3"/><path d="m23 23 7 7" stroke="white" stroke-width="3" stroke-linecap="round"/>
        </svg>
        <div><div style="font-weight:800;font-size:14px;color:#f4f7ff">S E M A N T I C</div><div style="font-size:11px;color:#9fb0c6">DOCUMENT WORKSPACE</div></div>
      </div>
    </div>""",
    unsafe_allow_html=True,
)
page = st.sidebar.radio(
    "Workspace",
    ["Overview", "Documents", "Search", "Evaluation", "About"],
    label_visibility="collapsed",
)
st.sidebar.divider()
st.sidebar.caption("LOCAL MODEL · PRIVATE INDEX")
st.sidebar.caption("all-MiniLM-L6-v2  ·  FAISS")

if page == "Overview":
    st.markdown('<div class="eyebrow">Workspace overview</div>', unsafe_allow_html=True)
    st.header("Your documents, at a glance")
    cols = st.columns(4)
    cols[0].metric("Documents", len(documents))
    cols[1].metric("Indexed passages", len(records))
    cols[2].metric("Searches this session", st.session_state.search_count)
    cols[3].metric("Index status", "Ready" if engine.store.index.ntotal == len(records) else "Check")
    st.markdown("""<div class="step-grid">
      <div class="step-card"><div class="step-no">01 · INPUT</div><div class="step-label">Upload</div><div class="step-sub">PDF · DOCX · TXT</div></div>
      <div class="step-card"><div class="step-no">02 · PREPARE</div><div class="step-label">Extract & chunk</div><div class="step-sub">500 words · 100 overlap</div></div>
      <div class="step-card"><div class="step-no">03 · REPRESENT</div><div class="step-label">Embed</div><div class="step-sub">384-dimensional vectors</div></div>
      <div class="step-card"><div class="step-no">04 · INDEX</div><div class="step-label">Store in FAISS</div><div class="step-sub">Normalized · persistent</div></div>
      <div class="step-card"><div class="step-no">05 · RETRIEVE</div><div class="step-label">Rank sources</div><div class="step-sub">Cosine similarity · top-K</div></div>
    </div>""", unsafe_allow_html=True)
    left, right = st.columns([1.1, 1])
    with left:
        st.subheader("Indexed sources")
        if documents:
            st.dataframe(pd.DataFrame(documents), use_container_width=True, hide_index=True)
        else:
            st.info("No documents yet. Open Documents to add your first source.")
    with right:
        st.subheader("Recent searches")
        if st.session_state.search_history:
            st.dataframe(pd.DataFrame(st.session_state.search_history[-6:][::-1]), use_container_width=True, hide_index=True)
        else:
            st.caption("Your recent queries will appear here.")
    st.caption(f"Embedding model: `{MODEL_NAME}` · Cosine similarity · Exact FAISS search")

elif page == "Documents":
    st.markdown('<div class="eyebrow">Knowledge base</div>', unsafe_allow_html=True)
    st.header("Manage your documents")
    st.write("Add PDF, DOCX, or TXT files. Each passage keeps its filename, page, and chunk reference.")
    uploads = st.file_uploader("Choose documents", type=["pdf", "docx", "txt"], accept_multiple_files=True)
    if st.button("Process documents", type="primary", disabled=not uploads):
        for uploaded in uploads:
            with st.status(f"Processing {uploaded.name}…", expanded=False) as status:
                try:
                    doc = extract_document(uploaded.name, uploaded.getvalue())
                    count, result = engine.add_document(doc)
                    if result == "duplicate":
                        status.update(label=f"Already indexed: {uploaded.name}", state="complete")
                    else:
                        status.update(label=f"Indexed {uploaded.name}: {count} passages", state="complete")
                except Exception as exc:
                    status.update(label=f"Could not process {uploaded.name}: {exc}", state="error")
        st.rerun()
    st.divider()
    st.subheader("Indexed sources")
    if documents:
        st.dataframe(pd.DataFrame(documents), use_container_width=True, hide_index=True)
        selected = st.selectbox(
            "Select a source to remove",
            [d["document_id"] for d in documents],
            format_func=lambda x: next(d["filename"] for d in documents if d["document_id"] == x),
        )
        if st.button("Remove selected source"):
            engine.store.remove_document(selected)
            st.success("Source removed from the index.")
            st.rerun()
    else:
        st.caption("Your indexed documents will appear here.")

elif page == "Search":
    st.markdown('<div class="eyebrow">Semantic retrieval</div>', unsafe_allow_html=True)
    st.header("Ask your documents")
    st.write("Describe the idea you are looking for. Results link back to the exact source passage.")
    if "semantic_query" not in st.session_state:
        st.session_state.semantic_query = ""
    st.markdown('<div class="tiny-label">TRY A DEMO QUESTION</div>', unsafe_allow_html=True)
    demo_cols = st.columns(3)
    demo_queries = [
        "How can people protect themselves from phishing?",
        "How does a model learn patterns from examples?",
        "How can sunlight and wind produce electricity?",
    ]
    for index, (col, demo_query) in enumerate(zip(demo_cols, demo_queries)):
        if col.button(demo_query, key=f"demo_query_{index}", use_container_width=True):
            st.session_state.semantic_query = demo_query
    with st.form("search_form"):
        query = st.text_input("Your question", key="semantic_query", placeholder="How can someone reduce the risk of phishing attacks?")
        options = st.columns([1, 1, 2])
        top_k = options[0].slider("Maximum results", 1, 20, DEFAULT_TOP_K)
        min_score = options[1].slider(
            "Minimum similarity",
            min_value=0.0,
            max_value=0.6,
            value=0.15,
            step=0.01,
            help="Hides weak matches below this cosine score. Similarity is not a probability.",
        )
        options[2].caption("A higher minimum score shows fewer, closer matches. Lower it to inspect more candidates.")
        submitted = st.form_submit_button("Search passages", type="primary")
    if submitted:
        try:
            started = time.perf_counter()
            results = engine.search(query, top_k)
            elapsed = (time.perf_counter() - started) * 1000
            st.session_state.search_count += 1
            st.session_state.search_history.append({"Query": query, "Results": len(results), "Time (ms)": round(elapsed, 1)})
            strong = [item for item in results if item["score"] >= min_score]
            weak = [item for item in results if item["score"] < min_score]
            if strong:
                st.caption(f"{len(strong)} closer match(es) · {elapsed:.1f} ms · cosine scores rank passages; they are not probabilities of correctness.")
                for rank, item in enumerate(strong, 1):
                    source = item["filename"]
                    if item.get("page_number") is not None:
                        source += f"  ·  Page {item['page_number']}"
                    source += f"  ·  Chunk {item['chunk_id']}"
                    with st.container(border=True):
                        heading = st.columns([4, 1])
                        heading[0].markdown(f"**{rank:02d}  {source}**")
                        heading[1].markdown(f'<span class="score-pill">{item["score"]:.3f} similarity</span>', unsafe_allow_html=True)
                        st.write(item["text"])
            elif results:
                st.info(f"No strong match met the {min_score:.2f} minimum similarity. The closest results are available below; try rephrasing or lowering the minimum.")
            else:
                st.info("No passages are indexed yet. Add documents in Documents to begin searching.")
            if weak:
                with st.expander(f"Show {len(weak)} low-similarity candidate(s)"):
                    st.caption("These are the nearest available passages, but their scores are below your selected threshold.")
                    for rank, item in enumerate(weak, len(strong) + 1):
                        source = item["filename"]
                        if item.get("page_number") is not None:
                            source += f" · Page {item['page_number']}"
                        source += f" · Chunk {item['chunk_id']} · {item['score']:.3f}"
                        st.markdown(f"**{rank:02d} · {source}**")
                        st.write(item["text"])
        except Exception as exc:
            st.error(str(exc))

elif page == "Evaluation":
    st.markdown('<div class="eyebrow">Measure retrieval quality</div>', unsafe_allow_html=True)
    st.header("Search evaluation")
    st.write("Metrics use labeled relevant document IDs. The convenience sample is derived from your current indexed passages; use reviewed, held-out queries for a meaningful benchmark.")
    dataset = sample_dataset(records)
    if not dataset:
        st.info("Index documents before running an evaluation.")
    else:
        with st.expander("Sample labeled queries", expanded=True):
            st.dataframe(pd.DataFrame(dataset), use_container_width=True, hide_index=True)
        if st.button("Run evaluation", type="primary"):
            try:
                metrics = evaluate(engine, dataset, DEFAULT_TOP_K)
                cols = st.columns(4)
                cols[0].metric("Precision@5", f"{metrics['precision_at_k']:.3f}")
                cols[1].metric("Recall@5", f"{metrics['recall_at_k']:.3f}")
                cols[2].metric("Mean reciprocal rank", f"{metrics['mrr']:.3f}")
                cols[3].metric("Average response", f"{metrics['avg_response_ms']:.1f} ms")
                chart = pd.DataFrame(
                    {
                        "Metric": ["Precision@5", "Recall@5", "MRR"],
                        "Score": [metrics["precision_at_k"], metrics["recall_at_k"], metrics["mrr"]],
                    }
                )
                st.plotly_chart(
                    px.bar(chart, x="Metric", y="Score", range_y=[0, 1], title="Retrieval metrics"),
                    use_container_width=True,
                )
                st.dataframe(pd.DataFrame(metrics["per_query"]), use_container_width=True, hide_index=True)
            except Exception as exc:
                st.error(f"Evaluation failed: {exc}")

else:
    st.markdown('<div class="eyebrow">Project notes</div>', unsafe_allow_html=True)
    st.header("About this search engine")
    st.write("Documents are extracted, divided into overlapping passages, and encoded locally with Sentence Transformers. FAISS ranks normalized passage vectors against your query using cosine similarity.")
    st.markdown(
        f"**Embedding model:** `{MODEL_NAME}`  \n"
        "**Vector index:** FAISS `IndexFlatIP`  \n"
        "**Source references:** filename, page where available, and chunk ID"
    )
    st.info("The first run downloads the model to the local Hugging Face cache. Your indexed text and vectors stay in this project's local storage. A similarity score is a ranking signal, not a confidence probability.")
    st.markdown("""<div class="step-grid">
      <div class="step-card"><div class="step-no">DOCUMENTS</div><div class="step-label">Text extraction</div><div class="step-sub">pypdf · python-docx · UTF-8</div></div>
      <div class="step-card"><div class="step-no">MODEL</div><div class="step-label">Sentence Transformer</div><div class="step-sub">all-MiniLM-L6-v2</div></div>
      <div class="step-card"><div class="step-no">SEARCH</div><div class="step-label">FAISS IndexFlatIP</div><div class="step-sub">Exact inner-product ranking</div></div>
      <div class="step-card"><div class="step-no">SOURCES</div><div class="step-label">Traceable metadata</div><div class="step-sub">Filename · page · chunk</div></div>
      <div class="step-card"><div class="step-no">EVALUATION</div><div class="step-label">Labeled retrieval metrics</div><div class="step-sub">P@K · R@K · MRR · latency</div></div>
    </div>""", unsafe_allow_html=True)

"""Medical Research RAG — Streamlit frontend."""

from dotenv import load_dotenv

load_dotenv(override=False)

import os
import shutil
import uuid

import streamlit as st
from langchain_groq import ChatGroq

from rag_pipeline import (
    EmbeddingManager,
    RAGRetriever,
    VectorStore,
    index_uploaded_pdf,
    rag_answer,
)
from ui_helpers import (
    escape_text,
    get_groq_api_key,
    get_groq_llm_model,
    render_safe_markdown_html,
)

# ─────────────────────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Medical RAG",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────
# CUSTOM CSS
# ─────────────────────────────────────────────────────────────
st.markdown(
    """
<style>
[data-testid="stAppViewContainer"] { background: #0f1117; }
[data-testid="stSidebar"]          { background: #161b27; border-right: 1px solid #2a2f3e; }
.rag-header {
    background: linear-gradient(135deg, #1a2744 0%, #0d3b6e 60%, #0a2a52 100%);
    border: 1px solid #2563eb44;
    border-radius: 16px;
    padding: 28px 36px;
    margin-bottom: 24px;
}
.rag-header h1 { color: #e2e8f0; font-size: 2rem; margin: 0 0 6px 0; }
.rag-header p  { color: #94a3b8; margin: 0; font-size: 0.95rem; }
.answer-card {
    background: #161b27;
    border: 1px solid #2a3650;
    border-left: 4px solid #2563eb;
    border-radius: 12px;
    padding: 22px 26px;
    margin: 16px 0;
    color: #e2e8f0;
    line-height: 1.7;
    font-size: 0.97rem;
}
.answer-card p { margin: 0 0 0.65rem 0; color: #e2e8f0; }
.answer-card ul, .answer-card ol { padding-left: 1.3rem; margin: 0 0 0.65rem 0; }
.answer-card li { margin-bottom: 0.35rem; color: #e2e8f0; }
.source-card {
    background: #0f1624;
    border: 1px solid #1e2d47;
    border-radius: 10px;
    padding: 14px 18px;
    margin: 8px 0;
    font-size: 0.88rem;
}
.source-rank  { color: #60a5fa; font-weight: 700; }
.source-file  { color: #a5b4fc; }
.source-meta  { color: #64748b; font-size: 0.82rem; }
.conf-row     { display: flex; align-items: center; gap: 12px; margin: 16px 0 8px; }
.conf-label   { color: #94a3b8; font-size: 0.88rem; white-space: nowrap; }
.conf-bar-bg  { flex: 1; background: #1e2d47; border-radius: 99px; height: 10px; }
.conf-fill    { height: 10px; border-radius: 99px; background: linear-gradient(90deg,#1d4ed8,#3b82f6); }
.conf-value   { color: #93c5fd; font-weight: 600; font-size: 0.88rem; white-space: nowrap; }
.chip-row { display: flex; gap: 10px; flex-wrap: wrap; margin: 8px 0 18px; }
.chip {
    background: #1e2d47; border: 1px solid #2a3f5f;
    border-radius: 999px; padding: 4px 14px;
    font-size: 0.82rem; color: #93c5fd;
}
[data-testid="stFileUploader"] > div {
    background: #161b27 !important;
    border: 2px dashed #2a3f5f !important;
    border-radius: 12px !important;
}
.pdf-item {
    background: #0f1624;
    border: 1px solid #1e2d47;
    border-radius: 8px;
    padding: 8px 12px;
    margin: 4px 0;
    font-size: 0.85rem;
    color: #cbd5e1;
}
.stButton > button {
    background: linear-gradient(135deg,#1d4ed8,#2563eb) !important;
    color: white !important; border: none !important;
    border-radius: 8px !important; font-weight: 600 !important;
    padding: 10px 24px !important;
}
.stButton > button:hover { opacity: 0.88 !important; }
.stTextArea textarea, .stTextInput input {
    background: #161b27 !important;
    border: 1px solid #2a3650 !important;
    color: #e2e8f0 !important;
    border-radius: 10px !important;
}
</style>
""",
    unsafe_allow_html=True,
)


# ─────────────────────────────────────────────────────────────
# SESSION-STATE & RESOURCES
# ─────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def get_embedding_manager() -> EmbeddingManager:
    """Load and share read-only PubMedBERT weights across sessions."""
    em = EmbeddingManager()
    em.load()
    return em


def get_session_vector_store() -> VectorStore:
    """Return a session-isolated FAISS VectorStore so users never share uploaded PDFs."""
    if "session_id" not in st.session_state:
        st.session_state.session_id = uuid.uuid4().hex[:12]
    if "vector_store" not in st.session_state:
        session_dir = os.path.join("./data/vector_store", st.session_state.session_id)
        st.session_state.vector_store = VectorStore(persist_dir=session_dir)
    return st.session_state.vector_store


def get_llm(api_key: str, model_name: str) -> ChatGroq:
    return ChatGroq(
        groq_api_key=api_key,
        model_name=model_name,
        temperature=0.1,
        max_tokens=1024,
    )


if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "last_result" not in st.session_state:
    st.session_state.last_result = None
if "uploader_key" not in st.session_state:
    st.session_state.uploader_key = 0

# ─────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🏥 Medical RAG")
    st.markdown("---")

    api_key = get_groq_api_key(st.secrets)

    st.markdown("### 📂 Upload Research Papers")
    uploaded_files = st.file_uploader(
        "Drop PDFs here",
        type=["pdf"],
        accept_multiple_files=True,
        key=f"pdf_uploader_{st.session_state.uploader_key}",
        help="Upload one or more biomedical research PDFs",
    )

    vs = get_session_vector_store()

    if uploaded_files:
        already_indexed = vs.indexed_files()
        new_files = [f for f in uploaded_files if f.name not in already_indexed]

        if new_files:
            em = get_embedding_manager()
            with st.spinner(f"Indexing {len(new_files)} new file(s)…"):
                for uf in new_files:
                    status_box = st.empty()
                    try:
                        info = index_uploaded_pdf(
                            pdf_bytes=uf.getvalue(),
                            filename=uf.name,
                            vector_store=vs,
                            embedding_manager=em,
                            status_callback=lambda msg: status_box.caption(msg),
                        )
                        status_box.empty()
                        st.success(f"✅ {uf.name} ({info['pages']} pages, {info['chunks']} chunks)")
                    except Exception as exc:
                        status_box.empty()
                        st.error(f"❌ {uf.name}: {exc}")
        else:
            st.info("All uploaded files are already indexed.")

    indexed = vs.indexed_files()
    if indexed:
        st.markdown("---")
        st.markdown(f"### 📚 Indexed Papers `{len(indexed)}`")
        for fname in sorted(indexed):
            f_col, del_col = st.columns([5, 1], vertical_alignment="center")
            with f_col:
                st.markdown(
                    f'<div class="pdf-item">📄 {escape_text(fname)}</div>',
                    unsafe_allow_html=True,
                )
            with del_col:
                if st.button("✕", key=f"del_{fname}", help=f"Remove {fname}"):
                    vs.delete_file(fname)
                    st.session_state.last_result = None
                    st.session_state.uploader_key += 1
                    st.rerun()

        if st.button("🗑️ Clear all papers", use_container_width=True):
            session_dir = os.path.join("./data/vector_store", st.session_state.session_id)
            shutil.rmtree(session_dir, ignore_errors=True)
            st.session_state.pop("vector_store", None)
            st.session_state.chat_history = []
            st.session_state.last_result = None
            st.session_state.uploader_key += 1
            st.rerun()

    st.markdown("---")
    st.markdown("### ⚙️ Retrieval Settings")
    top_k = st.slider("Chunks to retrieve (top-k)", 1, 10, 5)
    min_similarity = st.slider(
        "Minimum similarity",
        0.10,
        0.90,
        0.45,
        0.05,
        help="Higher = stricter (fewer, more relevant chunks). Lower = more lenient (broader recall).",
    )

# ─────────────────────────────────────────────────────────────
# MAIN PANEL
# ─────────────────────────────────────────────────────────────
st.markdown(
    """
<div class="rag-header">
  <h1>🏥 Medical Research RAG</h1>
  <p>Ask questions grounded in your uploaded biomedical papers — every answer is cited.</p>
</div>
""",
    unsafe_allow_html=True,
)

count = vs.count()
cols = st.columns(3)
cols[0].metric("Papers indexed", len(vs.indexed_files()))
cols[1].metric("Total chunks", count)
cols[2].metric("Embedding model", "PubMedBERT-768d")

st.markdown("---")

if not api_key:
    st.error(
        "⚠️ `GROQ_API_KEY` is not configured. Add it to `.env` (local), environment variables "
        "(Docker), or Streamlit Secrets."
    )
    st.stop()

if count == 0:
    st.info("👈 Upload at least one research PDF in the sidebar to begin.")
    st.stop()

st.markdown("### 💬 Ask a Question")
query = st.text_area(
    "Your medical question",
    placeholder=(
        "e.g. How does ER stress contribute to heart failure?\n"
        "e.g. What are the main findings about lactate in cardiovascular disease?"
    ),
    height=100,
    label_visibility="collapsed",
)

col_ask, col_clear = st.columns([1, 5])
with col_ask:
    ask_btn = st.button("🔍 Ask", use_container_width=True)
with col_clear:
    if st.button("🧹 Clear history", use_container_width=False):
        st.session_state.chat_history = []
        st.session_state.last_result = None
        st.rerun()

if ask_btn and query.strip():
    em = get_embedding_manager()
    retriever = RAGRetriever(vs, em)
    llm = get_llm(api_key, get_groq_llm_model(st.secrets))

    with st.spinner("🔎 Searching papers and generating answer…"):
        try:
            result = rag_answer(
                query=query.strip(),
                retriever=retriever,
                llm=llm,
                top_k=top_k,
                min_similarity=min_similarity,
            )
            st.session_state.last_result = result
            st.session_state.chat_history.append(
                {
                    "question": query.strip(),
                    "result": result,
                }
            )
        except Exception as exc:
            st.error(f"❌ Error: {exc}")

if st.session_state.last_result:
    r = st.session_state.last_result

    conf_pct = int(r["confidence"] * 100)
    conf_color = "#22c55e" if conf_pct >= 70 else "#f59e0b" if conf_pct >= 45 else "#ef4444"
    st.markdown(
        f"""
    <div class="conf-row">
      <span class="conf-label">Retrieval confidence</span>
      <div class="conf-bar-bg"><div class="conf-fill" style="width:{conf_pct}%;background:linear-gradient(90deg,#1d4ed8,{conf_color});"></div></div>
      <span class="conf-value">{conf_pct}%</span>
    </div>
    """,
        unsafe_allow_html=True,
    )

    st.markdown(
        f"""
    <div class="chip-row">
      <span class="chip">📄 {r['retrieved_count']} chunks retrieved</span>
      <span class="chip">📚 {len(r['sources'])} sources cited</span>
    </div>
    """,
        unsafe_allow_html=True,
    )

    st.markdown(
        f'<div class="answer-card">{render_safe_markdown_html(r["answer"])}</div>',
        unsafe_allow_html=True,
    )

    if r["sources"]:
        with st.expander("📚 Source details", expanded=True):
            for s in r["sources"]:
                sim_pct = int(s["similarity"] * 100)
                page_badge = f" · p. {escape_text(str(s['page']))}" if s.get("page") else ""
                st.markdown(
                    f"""
                <div class="source-card">
                  <span class="source-rank">#{s['rank']}</span>
                  <span class="source-file"> {escape_text(s['source_file'])}{page_badge}</span><br>
                  <span class="source-meta">
                    {escape_text(s['authors'])} · {escape_text(s['year'])}
                    &nbsp;|&nbsp; similarity: <b style="color:#60a5fa">{sim_pct}%</b>
                  </span><br>
                  <span class="source-meta" style="color:#475569">{escape_text(s['title'])}</span>
                </div>
                """,
                    unsafe_allow_html=True,
                )

if len(st.session_state.chat_history) > 1:
    st.markdown("---")
    st.markdown("### 🕘 Previous Questions")
    for entry in reversed(st.session_state.chat_history[:-1]):
        with st.expander(f"❓ {entry['question'][:90]}…"):
            r2 = entry["result"]
            st.markdown(
                f'<div class="answer-card">{render_safe_markdown_html(r2["answer"])}</div>',
                unsafe_allow_html=True,
            )
            if r2["sources"]:
                for s in r2["sources"]:
                    page_str = f", p. {s['page']}" if s.get("page") else ""
                    st.markdown(
                        f"**#{s['rank']}** `{s['source_file']}`{page_str} — {s['authors']}, {s['year']} "
                        f"(similarity: {int(s['similarity'] * 100)}%)"
                    )

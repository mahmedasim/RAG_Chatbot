"""
AI Season RAG Comparison Chatbot — Streamlit app.
Displays all 6 chunking-retrieval combinations (3 x 2) side by side for a
single user query, enabling direct visual comparison of method quality.

Run: streamlit run app.py
"""
import os

import streamlit as st
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings

import importlib
_chunking = importlib.import_module("3_chunking_methods")
_retrieval = importlib.import_module("4_retrieval_methods")
semantic_chunking = _chunking.semantic_chunking
sentence_chunking = _chunking.sentence_chunking
structure_aware_chunking = _chunking.structure_aware_chunking
similarity_threshold_search = _retrieval.similarity_threshold_search
reranking_retrieval = _retrieval.reranking_retrieval

load_dotenv()

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
KNOWLEDGE_BASE = "aiseason-document.txt"

# ── Design tokens (theme-agnostic via CSS variables) ─────────────────────────
# These map to Streamlit's native CSS variables so the app adapts to light/dark.
CHUNKING_COLORS = {
    "semantic":  {"var": "#14b8a6", "bg": "rgba(20,184,166,.12)",  "text": "var(--text-color)", "label": "Semantic"},
    "sentence":  {"var": "#6366f1", "bg": "rgba(99,102,241,.12)",  "text": "var(--text-color)", "label": "Sentence"},
    "structure": {"var": "#f59e0b", "bg": "rgba(245,158,11,.12)",  "text": "var(--text-color)", "label": "Structure"},
}
RETRIEVAL_COLORS = {
    "similarity": {"var": "#3b82f6", "bg": "rgba(59,130,246,.12)", "text": "var(--text-color)", "label": "Similarity"},
    "reranking":  {"var": "#8b5cf6", "bg": "rgba(139,92,246,.12)", "text": "var(--text-color)", "label": "Reranking"},
}

# ── CSS (theme-agnostic) ────────────────────────────────────────────────────
CUSTOM_CSS = """
<style>
/* ── Theme Variables ──────────────────────────────────────────────────────── */
:root {
    --bg:            var(--background-color, #ffffff);
    --bg-secondary:  var(--secondary-background-color, #f8fafc);
    --text:          var(--text-color, #1e293b);
    --text-muted:    #64748b;
    --text-dim:      #94a3b8;
    --border:        var(--border-color, #e2e8f0);
    --border-subtle: rgba(128,128,128,.15);
    --card-bg:       var(--secondary-background-color, #ffffff);
    --card-shadow:   0 4px 20px -2px rgba(0,0,0,.05);
    --card-shadow-hover: 0 8px 30px -4px rgba(0,0,0,.08);
    --radius:        10px;
    --radius-sm:     8px;
    --radius-pill:   20px;
    --accent-blue:   #3b82f6;
    --accent-teal:   #14b8a6;
    --accent-indigo: #6366f1;
    --accent-amber:  #f59e0b;
    --accent-violet: #8b5cf6;
    --danger-bg:     rgba(239,68,68,.08);
    --danger-border: rgba(239,68,68,.2);
    --danger-text:   #dc2626;
    --success-bg:    rgba(34,197,94,.08);
    --success-text:  #16a34a;
}

/* ── Global Reset ─────────────────────────────────────────────────────────── */
.block-container {
    padding-top: 2rem !important;
    max-width: 1200px;
}

/* ── Typography ───────────────────────────────────────────────────────────── */
.main-title {
    font-size: 1.85rem;
    font-weight: 700;
    color: var(--text);
    margin: 0 0 .2rem 0;
    letter-spacing: -0.025em;
    line-height: 1.2;
}
.main-subtitle {
    color: var(--text-muted);
    font-size: .92rem;
    margin: 0 0 .4rem 0;
    line-height: 1.55;
    max-width: 640px;
}
.main-subtitle strong { color: var(--text); font-weight: 600; }

/* ── Section Bar ──────────────────────────────────────────────────────────── */
.section-bar {
    background: var(--card-bg);
    border: 1px solid var(--border);
    color: var(--text);
    padding: .6rem 1rem;
    border-radius: var(--radius-sm);
    margin: 1.2rem 0 .5rem 0;
    font-weight: 600;
    font-size: .88rem;
    display: flex;
    align-items: center;
    gap: .5rem;
    box-shadow: var(--card-shadow);
}
.section-bar .icon { color: var(--accent-blue); }

/* ── Chunking Row Header ──────────────────────────────────────────────────── */
.chunk-row-header {
    display: inline-flex;
    align-items: center;
    gap: .5rem;
    margin: 1.2rem 0 .5rem 0;
    padding: .35rem .85rem;
    border-radius: var(--radius-sm);
    font-size: .82rem;
    font-weight: 600;
    letter-spacing: .01em;
    color: var(--text);
    background: var(--card-bg);
    border: 1px solid var(--border);
}
.chunk-row-header .dot {
    width: 8px; height: 8px;
    border-radius: 50%;
    flex-shrink: 0;
}

/* ── Result Cards ─────────────────────────────────────────────────────────── */
.rag-card {
    background: var(--card-bg);
    border: 1px solid var(--border-subtle);
    border-radius: var(--radius);
    padding: 1.1rem 1.25rem;
    margin-bottom: .75rem;
    box-shadow: var(--card-shadow);
    transition: box-shadow .2s ease, border-color .2s ease;
    border-top: 3px solid var(--card-accent, transparent);
}
.rag-card:hover {
    box-shadow: var(--card-shadow-hover);
    border-color: rgba(128,128,128,.25);
}
.rag-card .card-header {
    display: flex;
    align-items: center;
    gap: .4rem;
    flex-wrap: wrap;
    margin-bottom: .45rem;
}
.rag-card .answer {
    margin: .4rem 0;
    font-size: .9rem;
    line-height: 1.65;
    color: var(--text);
}
.rag-card .meta {
    font-size: .76rem;
    color: var(--text-dim);
    margin-top: .5rem;
    padding-top: .45rem;
    border-top: 1px solid var(--border-subtle);
    letter-spacing: .01em;
}

/* ── Badges (muted accent) ────────────────────────────────────────────────── */
.badge {
    display: inline-flex;
    align-items: center;
    gap: .3rem;
    font-size: .72rem;
    font-weight: 600;
    letter-spacing: .02em;
    padding: .2rem .6rem;
    border-radius: var(--radius-pill);
    line-height: 1.3;
    white-space: nowrap;
    border: 1px solid transparent;
}
.badge-mode {
    background: var(--bg-secondary);
    color: var(--text-muted);
    border-color: var(--border-subtle);
}

/* ── Chip / Pill Buttons (sample queries) ─────────────────────────────────── */
.stButton > button[key^="sample_"] {
    background: var(--card-bg) !important;
    color: var(--text) !important;
    border: 1px solid var(--border-subtle) !important;
    border-radius: var(--radius-pill) !important;
    font-size: .78rem !important;
    padding: .38rem .95rem !important;
    font-weight: 500 !important;
    transition: all .2s ease !important;
    text-align: left !important;
    white-space: nowrap !important;
    overflow: hidden !important;
    text-overflow: ellipsis !important;
    box-shadow: none !important;
}
.stButton > button[key^="sample_"]:hover {
    border-color: var(--accent-blue) !important;
    color: var(--accent-blue) !important;
    background: var(--bg-secondary) !important;
    box-shadow: 0 2px 8px rgba(59,130,246,.1) !important;
    transform: translateY(-1px);
}
.stButton > button[key^="sample_"]:active {
    transform: translateY(0);
}
.stButton > button[key^="sample_"]:focus {
    box-shadow: 0 0 0 2px rgba(59,130,246,.25) !important;
    border-color: var(--accent-blue) !important;
}

/* ── Ask Button ───────────────────────────────────────────────────────────── */
.stButton > button[data-testid="stBaseButton-primary"] {
    background: var(--accent-blue) !important;
    color: #ffffff !important;
    border: none !important;
    border-radius: var(--radius-sm) !important;
    font-weight: 600 !important;
    font-size: .88rem !important;
    padding: .5rem 1.8rem !important;
    letter-spacing: .01em;
    transition: all .15s ease !important;
    box-shadow: 0 1px 3px rgba(59,130,246,.3) !important;
}
.stButton > button[data-testid="stBaseButton-primary"]:hover {
    background: #2563eb !important;
    box-shadow: 0 4px 12px rgba(59,130,246,.35) !important;
}

/* ── Text Input ───────────────────────────────────────────────────────────── */
.stTextInput > div > div > input {
    background: var(--card-bg) !important;
    border: 1px solid var(--border-subtle) !important;
    border-radius: var(--radius) !important;
    color: var(--text) !important;
    font-size: .92rem !important;
    padding: .6rem .9rem !important;
    transition: border-color .2s ease, box-shadow .2s ease !important;
}
.stTextInput > div > div > input:focus {
    border-color: var(--accent-blue) !important;
    box-shadow: 0 0 0 3px rgba(59,130,246,.1) !important;
}
.stTextInput > div > div > input::placeholder {
    color: var(--text-dim) !important;
}
.stTextInput > label {
    color: var(--text) !important;
    font-weight: 500 !important;
    font-size: .85rem !important;
}

/* ── Sidebar ──────────────────────────────────────────────────────────────── */
section[data-testid="stSidebar"] {
    border-right: 1px solid var(--border-subtle) !important;
}
section[data-testid="stSidebar"] .stMarkdown h3,
section[data-testid="stSidebar"] .stMarkdown h4 {
    color: var(--text) !important;
}
section[data-testid="stSidebar"] .stCaption,
section[data-testid="stSidebar"] .stMarkdown p {
    color: var(--text-muted) !important;
}
section[data-testid="stSidebar"] hr {
    border-color: var(--border-subtle) !important;
    opacity: .6;
}
section[data-testid="stSidebar"] .stSlider label {
    color: var(--text) !important;
    font-weight: 500 !important;
    font-size: .82rem !important;
}
section[data-testid="stSidebar"] .stSlider [data-baseweb="thumb"] {
    border-color: var(--accent-blue) !important;
    box-shadow: 0 1px 4px rgba(0,0,0,.15) !important;
}
section[data-testid="stSidebar"] .stSlider [data-baseweb="track"] {
    background: var(--border) !important;
}

/* ── Sidebar Status Card ──────────────────────────────────────────────────── */
.sidebar-status-card {
    background: var(--card-bg);
    border: 1px solid var(--border-subtle);
    border-radius: var(--radius-sm);
    padding: .7rem .85rem;
    margin-bottom: .5rem;
}
.sidebar-status-card .status-label {
    font-size: .72rem;
    font-weight: 600;
    letter-spacing: .04em;
    text-transform: uppercase;
    color: var(--text-dim);
    margin-bottom: .3rem;
}
.sidebar-badge {
    display: inline-flex;
    align-items: center;
    gap: .3rem;
    font-size: .73rem;
    font-weight: 600;
    padding: .2rem .6rem;
    border-radius: var(--radius-pill);
    margin: .12rem .2rem .12rem 0;
}

/* ── Status Indicators ────────────────────────────────────────────────────── */
.status-live {
    display: inline-flex;
    align-items: center;
    gap: .4rem;
    font-weight: 600;
    font-size: .85rem;
    color: var(--success-text);
}
.status-live .dot {
    width: 8px; height: 8px;
    border-radius: 50%;
    background: #22c55e;
    box-shadow: 0 0 6px rgba(34,197,94,.45);
    animation: pulse-live 2s ease-in-out infinite;
}
.status-mock {
    display: inline-flex;
    align-items: center;
    gap: .4rem;
    font-weight: 600;
    font-size: .85rem;
    color: var(--accent-amber);
}
.status-mock .dot {
    width: 8px; height: 8px;
    border-radius: 50%;
    background: var(--accent-amber);
    box-shadow: 0 0 6px rgba(245,158,11,.4);
}
@keyframes pulse-live {
    0%, 100% { opacity: 1; }
    50% { opacity: .6; }
}

/* ── Alert: Not Found ─────────────────────────────────────────────────────── */
.alert-not-found {
    background: var(--danger-bg);
    border: 1px solid var(--danger-border);
    border-radius: var(--radius-sm);
    padding: .6rem .9rem;
    color: var(--danger-text);
    font-size: .86rem;
    margin: .4rem 0;
    line-height: 1.5;
}

/* ── Expander (borderless, clean) ─────────────────────────────────────────── */
div[data-testid="stExpander"] {
    border: 1px solid var(--border-subtle) !important;
    border-radius: var(--radius-sm) !important;
    background: var(--card-bg) !important;
    box-shadow: none !important;
}
div[data-testid="stExpander"] summary {
    font-size: .8rem !important;
    color: var(--text-muted) !important;
    font-weight: 500 !important;
    padding: .45rem .7rem !important;
}
div[data-testid="stExpander"] summary:hover {
    color: var(--accent-blue) !important;
}
div[data-testid="stExpander"] .stMarkdown code,
div[data-testid="stExpander"] .stTextArea textarea {
    font-family: 'SF Mono', 'Cascadia Code', 'Fira Code', Consolas, monospace !important;
    font-size: .8rem !important;
    line-height: 1.5 !important;
    background: var(--bg-secondary) !important;
    border-radius: var(--radius-sm) !important;
}

/* ── Spinner ──────────────────────────────────────────────────────────────── */
.stSpinner > div {
    border-color: var(--accent-blue) transparent transparent transparent !important;
}

/* ── Alerts ───────────────────────────────────────────────────────────────── */
.stAlert[data-baseweb="notification"][kind="positive"] {
    background: var(--success-bg) !important;
    border-color: rgba(34,197,94,.25) !important;
    color: var(--success-text) !important;
}
.stAlert[data-baseweb="notification"][kind="error"] {
    background: var(--danger-bg) !important;
    border-color: var(--danger-border) !important;
    color: var(--danger-text) !important;
}
.stAlert[data-baseweb="notification"][kind="info"] {
    background: rgba(59,130,246,.06) !important;
    border-color: rgba(59,130,246,.2) !important;
    color: var(--accent-blue) !important;
}

/* ── Divider ──────────────────────────────────────────────────────────────── */
hr {
    border-color: var(--border-subtle) !important;
    opacity: .5;
}

/* ── Markdown strong/links in cards ───────────────────────────────────────── */
.rag-card strong { color: var(--text); }
.rag-card a { color: var(--accent-blue); }
</style>
"""


# ── Helpers ──────────────────────────────────────────────────────────────────
def use_mock():
    key = os.getenv("GROQ_API_KEY", "").strip()
    provider = os.getenv("LLM_PROVIDER", "mock").strip().lower()
    return provider == "mock" or not key or key == "your_groq_key_here"


def build_vectorstores(text):
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    stores = {}
    stores["semantic"] = Chroma.from_documents(
        documents=semantic_chunking(text, source_name="aiseason_document.txt"),
        embedding=embeddings,
        collection_metadata={"hnsw:space": "cosine"},
    )
    stores["sentence"] = Chroma.from_documents(
        documents=sentence_chunking(text, source_name="aiseason_document.txt"),
        embedding=embeddings,
        collection_metadata={"hnsw:space": "cosine"},
    )
    stores["structure"] = Chroma.from_documents(
        documents=structure_aware_chunking(text, source_name="aiseason_document.txt"),
        embedding=embeddings,
        collection_metadata={"hnsw:space": "cosine"},
    )
    return stores


def retrieve_and_answer(stores, question, top_k=3, score_threshold=0.2):
    results = {}
    for chunking in ["semantic", "sentence", "structure"]:
        vectorstore = stores[chunking]
        for retrieval in ["similarity", "reranking"]:
            if retrieval == "similarity":
                docs = similarity_threshold_search(
                    vectorstore, question, top_k=top_k, score_threshold=score_threshold
                )
            else:
                docs = reranking_retrieval(
                    vectorstore, question, initial_k=10, final_k=top_k
                )
            if not docs:
                docs = vectorstore.as_retriever(search_kwargs={"k": top_k}).invoke(question)

            context = "\n".join([f"- {d.page_content}" for d in docs])
            prompt = (
                f"Answer this question using ONLY the context below.\n\n"
                f"Context:\n{context}\n\n"
                f"Question: {question}\n\n"
                f"RULES: If the answer is not in the context, say "
                f"\"Not found in the provided documents.\"\n"
                f"Do not hallucinate or make up information. Be concise."
            )

            mock = use_mock()
            if mock:
                answer = (
                    f"Based on {len(docs)} retrieved chunks: {docs[0].page_content[:300]}..."
                    if docs else "No relevant documents found."
                )
            else:
                llm = ChatGroq(
                    model=os.getenv("GROQ_MODEL", "llama-3.1-8b-instant"),
                    temperature=0.2,
                )
                result = llm.invoke([
                    SystemMessage(content=(
                        "You are a helpful assistant that answers questions based ONLY "
                        "on the provided context. If the context does not contain the "
                        "answer, say 'Not found in the provided documents.'"
                    )),
                    HumanMessage(content=prompt),
                ])
                answer = result.content

            results[(chunking, retrieval)] = {
                "docs": docs,
                "answer": answer,
                "context_length": sum(len(d.page_content) for d in docs),
                "mock": mock,
            }
    return results


def render_card(chunking, retrieval, data):
    ck = CHUNKING_COLORS[chunking]
    rt = RETRIEVAL_COLORS[retrieval]
    mode = "Mock" if data["mock"] else "Groq"

    answer_lower = data["answer"].lower()
    is_not_found = "not found" in answer_lower or "no relevant" in answer_lower

    if is_not_found:
        answer_html = f'<div class="alert-not-found">{data["answer"]}</div>'
    else:
        answer_html = f'<div class="answer">{data["answer"]}</div>'

    st.markdown(
        f"""
        <div class="rag-card" style="--card-accent: {ck['var']};">
            <div class="card-header">
                <span class="badge" style="background:{ck['bg']};">
                    {ck['label']} Chunking
                </span>
                <span class="badge" style="background:{rt['bg']};">
                    {rt['label']} Retrieval
                </span>
                <span class="badge badge-mode">{mode}</span>
            </div>
            {answer_html}
            <div class="meta">
                {len(data['docs'])} chunks &middot; {data['context_length']:,} chars context
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    with st.expander(f"View source chunks ({len(data['docs'])})", expanded=False):
        for i, doc in enumerate(data["docs"], 1):
            score_parts = []
            if "similarity_score" in doc.metadata:
                score_parts.append(f"sim={doc.metadata['similarity_score']}")
            if "combined_score" in doc.metadata:
                score_parts.append(f"combined={doc.metadata['combined_score']}")
                score_parts.append(f"vec={doc.metadata['vector_score']}")
                score_parts.append(f"bm25={doc.metadata['bm25_score']}")
            score_str = f"  \u2014  {', '.join(score_parts)}" if score_parts else ""
            st.markdown(f"**Chunk {i}{score_str}**")
            st.code(doc.page_content[:500], language=None)
            if i < len(data["docs"]):
                st.caption("")


def render_chunk_row_header(chunking):
    ck = CHUNKING_COLORS[chunking]
    st.markdown(
        f'<div class="chunk-row-header">'
        f'<span class="dot" style="background:{ck["var"]};"></span>'
        f'{ck["label"]} Chunking</div>',
        unsafe_allow_html=True,
    )


# ── App ──────────────────────────────────────────────────────────────────────
st.set_page_config(page_title="AI Season RAG Comparison", layout="wide")
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# --- Sidebar ---
with st.sidebar:
    # System status card
    mock = use_mock()
    model_name = "mock" if mock else os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")
    status_cls = "status-mock" if mock else "status-live"
    status_label = "Mock Mode" if mock else "Live"
    st.markdown(
        f"""
        <div class="sidebar-status-card">
            <div class="status-label">System Status</div>
            <div class="{status_cls}"><span class="dot"></span> {status_label}</div>
            <div style="font-size:.76rem;color:var(--text-dim);margin-top:.25rem;">
                Model: {model_name}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if mock:
        st.caption("Add GROQ_API_KEY to .env for live responses.")

    st.divider()

    st.markdown("#### Parameters")
    top_k = st.slider("Top-K results", 1, 5, 3, help="Chunks to retrieve per method")
    score_threshold = st.slider(
        "Similarity threshold", 0.0, 1.0, 0.2, 0.05,
        help="Min similarity to keep a chunk (similarity method only)",
    )

    st.divider()

    st.markdown("#### Methods")
    st.markdown("**Chunking**")
    for key, ck in CHUNKING_COLORS.items():
        st.markdown(
            f'<span class="sidebar-badge" style="background:{ck["bg"]};">'
            f'{ck["label"]}</span>',
            unsafe_allow_html=True,
        )
    st.markdown("**Retrieval**")
    for key, rt in RETRIEVAL_COLORS.items():
        st.markdown(
            f'<span class="sidebar-badge" style="background:{rt["bg"]};">'
            f'{rt["label"]}</span>',
            unsafe_allow_html=True,
        )

    st.divider()
    st.caption("3 chunking x 2 retrieval = 6 combinations.")

# --- Header ---
st.markdown(
    '<div class="main-title">AI Season RAG Comparison</div>'
    '<p class="main-subtitle">'
    "Compare <strong>3 chunking strategies</strong> paired with "
    "<strong>2 retrieval techniques</strong> \u2014 all 6 combinations shown "
    "side by side for a single query."
    "</p>",
    unsafe_allow_html=True,
)

# --- Knowledge base status ---
if not os.path.exists(KNOWLEDGE_BASE):
    st.error(f"Knowledge base not found: {KNOWLEDGE_BASE}")
    st.stop()

text = open(KNOWLEDGE_BASE, encoding="utf-8").read()

if "stores" not in st.session_state:
    with st.spinner("Building vector stores for 3 chunking methods (first run ~60s)..."):
        st.session_state.stores = build_vectorstores(text)
    counts = {k: len(v.get()["ids"]) for k, v in st.session_state.stores.items()}
    st.success(
        f"Indexed  |  Semantic: {counts['semantic']}  |  "
        f"Sentence: {counts['sentence']}  |  Structure: {counts['structure']}  chunks"
    )

# --- Query input ---
if "question" not in st.session_state:
    st.session_state.question = "How much does AI Season cost and is there a discount?"

question = st.text_input(
    "Ask a question about AI Season",
    value=st.session_state.question,
    key="question_input",
    placeholder="e.g. How much does AI Season cost?",
)

# Sample chips
sample_queries = [
    "How much does AI Season cost and is there a discount?",
    "Who founded AI Season and what university did they attend?",
    "What are the five curriculum pillars of AI Season?",
    "How does AI Season compare to PIAIC?",
    "When does Cohort 01 start and end?",
    "What is the difference between LangChain and LangGraph?",
]
st.markdown(
    '<span style="font-size:.78rem;color:var(--text-dim);font-weight:500;letter-spacing:.03em;">'
    'SAMPLE QUERIES</span>',
    unsafe_allow_html=True,
)
chip_cols = st.columns(3)
for i, sq in enumerate(sample_queries):
    with chip_cols[i % 3]:
        if st.button(sq, key=f"sample_{i}", use_container_width=True):
            st.session_state.question = sq
            st.rerun()

# --- Run ---
st.divider()
if st.button("Ask", type="primary", use_container_width=False):
    with st.spinner("Running 6 chunking-retrieval combinations..."):
        results = retrieve_and_answer(
            st.session_state.stores, question, top_k, score_threshold
        )

    st.markdown(
        f'<div class="section-bar">'
        f'<span class="icon">&#9654;</span> '
        f'Results for: &ldquo;{question}&rdquo;'
        f'</div>',
        unsafe_allow_html=True,
    )

    for chunking in ["semantic", "sentence", "structure"]:
        render_chunk_row_header(chunking)
        col1, col2 = st.columns(2)
        for retrieval, col in zip(["similarity", "reranking"], [col1, col2]):
            with col:
                render_card(chunking, retrieval, results[(chunking, retrieval)])

    st.success("Comparison complete.")

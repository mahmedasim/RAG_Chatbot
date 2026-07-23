"""
AI Season RAG Comparison Chatbot — Streamlit app.
Displays all 6 chunking-retrieval combinations (3 × 2) side by side for a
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

# ── Design tokens ────────────────────────────────────────────────────────────
CHUNKING_COLORS = {
    "semantic":  {"hex": "#0d9488", "bg": "#ccfbf1", "text": "#065f46", "label": "Semantic"},
    "sentence":  {"hex": "#4f46e5", "bg": "#e0e7ff", "text": "#3730a3", "label": "Sentence"},
    "structure": {"hex": "#d97706", "bg": "#fef3c7", "text": "#92400e", "label": "Structure"},
}
RETRIEVAL_COLORS = {
    "similarity": {"hex": "#2563eb", "bg": "#dbeafe", "text": "#1e40af", "label": "Similarity"},
    "reranking":  {"hex": "#7c3aed", "bg": "#ede9fe", "text": "#5b21b6", "label": "Reranking"},
}

# ── CSS ──────────────────────────────────────────────────────────────────────
CUSTOM_CSS = """
<style>
/* ── Reset & Global ──────────────────────────────────────────────────────── */
.stApp, [data-testid="stAppViewContainer"] {
    background-color: #F8FAFC !important;
}
section[data-testid="stSidebar"] {
    background-color: #F1F5F9 !important;
    border-right: 1px solid #E2E8F0;
}
.block-container {
    padding-top: 2rem !important;
    max-width: 1200px;
}

/* ── Typography ──────────────────────────────────────────────────────────── */
.main-title {
    font-size: 1.75rem;
    font-weight: 700;
    color: #0F172A;
    margin: 0 0 .15rem 0;
    letter-spacing: -0.02em;
}
.main-subtitle {
    color: #64748B;
    font-size: .95rem;
    margin: 0 0 .3rem 0;
    line-height: 1.5;
    max-width: 700px;
}
.main-subtitle strong { color: #334155; }

/* ── Section bar (results header) ────────────────────────────────────────── */
.section-bar {
    background: #F1F5F9;
    border: 1px solid #E2E8F0;
    color: #0F172A;
    padding: .55rem 1rem;
    border-radius: 8px;
    margin: 1.2rem 0 .5rem 0;
    font-weight: 600;
    font-size: .9rem;
    display: flex;
    align-items: center;
    gap: .5rem;
}
.section-bar .icon { font-size: 1rem; color: #2563EB; }

/* ── Chunking row header ─────────────────────────────────────────────────── */
.chunk-row-header {
    display: inline-flex;
    align-items: center;
    gap: .45rem;
    margin: 1.1rem 0 .45rem 0;
    padding: .3rem .75rem;
    border-radius: 6px;
    font-size: .85rem;
    font-weight: 600;
}
.chunk-row-header .dot {
    width: 8px; height: 8px;
    border-radius: 50%;
    flex-shrink: 0;
}

/* ── Result cards ────────────────────────────────────────────────────────── */
.rag-card {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 10px;
    padding: 1.15rem 1.3rem;
    margin-bottom: .75rem;
    border-left: 4px solid var(--card-accent, #94A3B8);
    box-shadow: 0 1px 3px rgba(0,0,0,.06), 0 1px 2px rgba(0,0,0,.04);
    transition: box-shadow .15s ease;
}
.rag-card:hover {
    box-shadow: 0 4px 12px rgba(0,0,0,.08), 0 2px 4px rgba(0,0,0,.04);
}
.rag-card .card-header {
    display: flex;
    align-items: center;
    gap: .4rem;
    flex-wrap: wrap;
    margin-bottom: .5rem;
}
.rag-card .answer {
    margin: .45rem 0;
    font-size: .9rem;
    line-height: 1.6;
    color: #334155;
}
.rag-card .meta {
    font-size: .78rem;
    color: #94A3B8;
    margin-top: .4rem;
    padding-top: .4rem;
    border-top: 1px solid #F1F5F9;
}

/* ── Badges (soft pastel with dark text) ─────────────────────────────────── */
.badge {
    display: inline-flex;
    align-items: center;
    gap: .3rem;
    font-size: .72rem;
    font-weight: 600;
    letter-spacing: .02em;
    padding: .2rem .6rem;
    border-radius: 5px;
    line-height: 1.3;
    white-space: nowrap;
}
.badge-mode {
    background: #F1F5F9;
    color: #475569;
    border: 1px solid #E2E8F0;
}

/* ── Chip buttons (sample queries) ───────────────────────────────────────── */
.stButton > button[key^="sample_"] {
    background: #FFFFFF !important;
    color: #334155 !important;
    border: 1px solid #E2E8F0 !important;
    border-radius: 20px !important;
    font-size: .8rem !important;
    padding: .35rem .9rem !important;
    font-weight: 500 !important;
    transition: all .15s ease !important;
    text-align: left !important;
    white-space: nowrap !important;
    overflow: hidden !important;
    text-overflow: ellipsis !important;
}
.stButton > button[key^="sample_"]:hover {
    background: #F1F5F9 !important;
    border-color: #CBD5E1 !important;
    color: #0F172A !important;
}
.stButton > button[key^="sample_"]:focus {
    box-shadow: 0 0 0 2px #BFDBFE !important;
    border-color: #2563EB !important;
}

/* ── Ask button ──────────────────────────────────────────────────────────── */
.stButton > button[data-testid="stBaseButton-primary"] {
    background: #2563EB !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 8px !important;
    font-weight: 600 !important;
    padding: .45rem 1.5rem !important;
    transition: background .15s ease !important;
}
.stButton > button[data-testid="stBaseButton-primary"]:hover {
    background: #1D4ED8 !important;
}

/* ── Text input ──────────────────────────────────────────────────────────── */
.stTextInput > div > div > input {
    background: #FFFFFF !important;
    border: 1.5px solid #E2E8F0 !important;
    border-radius: 8px !important;
    color: #0F172A !important;
    font-size: .92rem !important;
    padding: .55rem .85rem !important;
}
.stTextInput > div > div > input:focus {
    border-color: #2563EB !important;
    box-shadow: 0 0 0 3px rgba(37,99,235,.12) !important;
}
.stTextInput > div > div > input::placeholder {
    color: #94A3B8 !important;
}

/* ── Sidebar elements ────────────────────────────────────────────────────── */
section[data-testid="stSidebar"] .stMarkdown h3,
section[data-testid="stSidebar"] .stMarkdown h4 {
    color: #0F172A !important;
}
section[data-testid="stSidebar"] .stCaption {
    color: #64748B !important;
}
section[data-testid="stSidebar"] hr {
    border-color: #E2E8F0 !important;
}
section[data-testid="stSidebar"] .stSlider label {
    color: #334155 !important;
    font-weight: 500 !important;
}
section[data-testid="stSidebar"] .stSlider [data-baseweb="thumb"] {
    border-color: #2563EB !important;
}
section[data-testid="stSidebar"] .stSlider [data-baseweb="track"] {
    background: #E2E8F0 !important;
}

/* ── Sidebar badges ──────────────────────────────────────────────────────── */
.sidebar-badge {
    display: inline-flex;
    align-items: center;
    gap: .3rem;
    font-size: .75rem;
    font-weight: 600;
    padding: .22rem .65rem;
    border-radius: 5px;
    margin: .15rem .25rem .15rem 0;
}

/* ── Status indicators ───────────────────────────────────────────────────── */
.status-live {
    display: inline-flex;
    align-items: center;
    gap: .4rem;
    font-weight: 600;
    color: #065F46;
}
.status-live .dot {
    width: 9px; height: 9px;
    border-radius: 50%;
    background: #22C55E;
    box-shadow: 0 0 6px rgba(34,197,94,.4);
}
.status-mock {
    display: inline-flex;
    align-items: center;
    gap: .4rem;
    font-weight: 600;
    color: #92400E;
}
.status-mock .dot {
    width: 9px; height: 9px;
    border-radius: 50%;
    background: #F59E0B;
    box-shadow: 0 0 6px rgba(245,158,11,.4);
}

/* ── Warning / not-found alert ───────────────────────────────────────────── */
.alert-not-found {
    background: #FEF2F2;
    border: 1px solid #FECACA;
    border-radius: 8px;
    padding: .6rem .9rem;
    color: #991B1B;
    font-size: .88rem;
    margin: .4rem 0;
}

/* ── Expander styling ────────────────────────────────────────────────────── */
.streamlit-expanderHeader {
    background: #F8FAFC !important;
    border: 1px solid #E2E8F0 !important;
    border-radius: 6px !important;
    font-size: .82rem !important;
    color: #475569 !important;
}
.streamlit-expanderHeader:hover {
    background: #F1F5F9 !important;
}

/* ── Spinner ─────────────────────────────────────────────────────────────── */
.stSpinner > div {
    border-color: #2563EB transparent transparent transparent !important;
}

/* ── Success / info messages ─────────────────────────────────────────────── */
.stAlert[data-baseweb="notification"][kind="positive"] {
    background: #F0FDF4 !important;
    border-color: #BBF7D0 !important;
    color: #166534 !important;
}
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

    # Check if answer indicates not found
    answer_lower = data["answer"].lower()
    is_not_found = "not found" in answer_lower or "no relevant" in answer_lower

    if is_not_found:
        answer_html = (
            f'<div class="alert-not-found">{data["answer"]}</div>'
        )
    else:
        answer_html = f'<div class="answer">{data["answer"]}</div>'

    st.markdown(
        f"""
        <div class="rag-card" style="--card-accent: {ck['hex']};">
            <div class="card-header">
                <span class="badge" style="background:{ck['bg']};color:{ck['text']};">
                    {ck['label']} Chunking
                </span>
                <span class="badge" style="background:{rt['bg']};color:{rt['text']};">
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
    with st.expander(f"Retrieved chunks ({len(data['docs'])})", expanded=False):
        for i, doc in enumerate(data["docs"], 1):
            score_parts = []
            if "similarity_score" in doc.metadata:
                score_parts.append(f"similarity={doc.metadata['similarity_score']}")
            if "combined_score" in doc.metadata:
                score_parts.append(f"combined={doc.metadata['combined_score']}")
                score_parts.append(f"vec={doc.metadata['vector_score']}")
                score_parts.append(f"bm25={doc.metadata['bm25_score']}")
            score_str = f"  — {', '.join(score_parts)}" if score_parts else ""
            st.markdown(f"**Chunk {i}{score_str}**")
            st.text(doc.page_content[:500])
            if i < len(data["docs"]):
                st.caption("")


def render_chunk_row_header(chunking):
    ck = CHUNKING_COLORS[chunking]
    st.markdown(
        f'<div class="chunk-row-header" style="background:{ck["bg"]};color:{ck["text"]};">'
        f'<span class="dot" style="background:{ck["hex"]};"></span>'
        f'{ck["label"]} Chunking</div>',
        unsafe_allow_html=True,
    )


# ── App ──────────────────────────────────────────────────────────────────────
st.set_page_config(page_title="AI Season RAG Comparison", layout="wide")
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# --- Sidebar ---
with st.sidebar:
    st.markdown("### Configuration")

    mock = use_mock()
    if mock:
        st.markdown(
            '<div class="status-mock"><span class="dot"></span> Mock Mode</div>',
            unsafe_allow_html=True,
        )
        st.caption("No Groq API key — using template answers.")
    else:
        st.markdown(
            '<div class="status-live"><span class="dot"></span> Live (Groq)</div>',
            unsafe_allow_html=True,
        )
        model = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")
        st.caption(f"Model: {model}")

    st.divider()

    top_k = st.slider("Top-K results", 1, 5, 3, help="Number of chunks to retrieve per method")
    score_threshold = st.slider(
        "Similarity threshold", 0.0, 1.0, 0.2, 0.05,
        help="Minimum similarity score to keep a chunk (similarity method only)",
    )

    st.divider()

    st.markdown("#### Methods")
    st.markdown("**Chunking**")
    for key, ck in CHUNKING_COLORS.items():
        st.markdown(
            f'<span class="sidebar-badge" style="background:{ck["bg"]};color:{ck["text"]};">'
            f'{ck["label"]}</span>',
            unsafe_allow_html=True,
        )
    st.markdown("**Retrieval**")
    for key, rt in RETRIEVAL_COLORS.items():
        st.markdown(
            f'<span class="sidebar-badge" style="background:{rt["bg"]};color:{rt["text"]};">'
            f'{rt["label"]}</span>',
            unsafe_allow_html=True,
        )

    st.divider()
    st.caption("3 chunking x 2 retrieval = 6 combinations compared side by side.")

# --- Header ---
st.markdown(
    '<div class="main-title">AI Season RAG Comparison</div>'
    '<p class="main-subtitle">'
    "Compare <strong>3 chunking strategies</strong> paired with "
    "<strong>2 retrieval techniques</strong> — all 6 combinations shown "
    "side by side for a single query. AI Season is a live, online "
    "AI Agents bootcamp (6 weeks, 18 sessions)."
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
    '<span style="font-size:.82rem;color:#94A3B8;font-weight:500;">Try a sample:</span>',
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

    st.success("Comparison complete — scan the cards above to see how each combination performs.")

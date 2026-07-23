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
    "semantic":  ("#0d9488", "Semantic"),   # teal
    "sentence":  ("#4f46e5", "Sentence"),   # indigo
    "structure": ("#d97706", "Structure"),  # amber
}
RETRIEVAL_COLORS = {
    "similarity": ("#2563eb", "Similarity"),
    "reranking":  ("#7c3aed", "Reranking"),
}

# ── CSS ──────────────────────────────────────────────────────────────────────
CUSTOM_CSS = """
<style>
/* --- global --- */
.block-container { padding-top: 1.5rem; }

/* --- result cards --- */
.rag-card {
    background: #fff;
    border: 1px solid #e2e8f0;
    border-radius: 10px;
    padding: 1.2rem 1.4rem;
    margin-bottom: 1rem;
    border-top: 4px solid var(--card-accent, #94a3b8);
    box-shadow: 0 1px 3px rgba(0,0,0,.06);
}
.rag-card h4 {
    margin: 0 0 .15rem 0;
    font-size: 1.05rem;
    color: #1e293b;
}
.rag-card .badge {
    display: inline-block;
    font-size: .7rem;
    font-weight: 600;
    letter-spacing: .03em;
    padding: .15rem .55rem;
    border-radius: 4px;
    color: #fff;
    margin-right: .35rem;
    vertical-align: middle;
}
.rag-card .answer {
    margin: .6rem 0;
    font-size: .92rem;
    line-height: 1.55;
    color: #334155;
}
.rag-card .meta {
    font-size: .78rem;
    color: #64748b;
    margin-top: .4rem;
}

/* --- sidebar status --- */
.status-dot {
    display: inline-block;
    width: 10px; height: 10px;
    border-radius: 50%;
    margin-right: 6px;
    vertical-align: middle;
}
.status-live  { background: #22c55e; box-shadow: 0 0 6px #22c55e88; }
.status-mock  { background: #f59e0b; box-shadow: 0 0 6px #f59e0b88; }

/* --- section header bar --- */
.section-bar {
    background: linear-gradient(135deg, #1e293b 0%, #334155 100%);
    color: #f8fafc;
    padding: .6rem 1rem;
    border-radius: 8px;
    margin: 1rem 0 .6rem 0;
    font-weight: 600;
    font-size: .95rem;
    display: flex;
    align-items: center;
    gap: .5rem;
}
.section-bar .icon { font-size: 1.1rem; }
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
    hex_color, chunk_label = CHUNKING_COLORS[chunking]
    _, ret_label = RETRIEVAL_COLORS[retrieval]
    mode = "Mock" if data["mock"] else "Groq"

    st.markdown(
        f"""
        <div class="rag-card" style="--card-accent: {hex_color};">
            <h4>
                <span class="badge" style="background:{hex_color};">{chunk_label} Chunking</span>
                <span class="badge" style="background:{RETRIEVAL_COLORS[retrieval][0]};">{ret_label} Retrieval</span>
                <span class="badge" style="background:#64748b;">{mode}</span>
            </h4>
            <div class="answer">{data['answer']}</div>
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


# ── App ──────────────────────────────────────────────────────────────────────
st.set_page_config(page_title="AI Season RAG Comparison", layout="wide")
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# --- Sidebar ---
with st.sidebar:
    st.markdown("### Configuration")

    mock = use_mock()
    if mock:
        st.markdown(
            '<span class="status-dot status-mock"></span> <strong>Mock Mode</strong>',
            unsafe_allow_html=True,
        )
        st.caption("No Groq API key — using template answers. Add GROQ_API_KEY to .env for live responses.")
    else:
        st.markdown(
            '<span class="status-dot status-live"></span> <strong>Live (Groq)</strong>',
            unsafe_allow_html=True,
        )
        model = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")
        st.caption(f"Model: {model}")

    st.divider()

    top_k = st.slider("Top-K results", 1, 5, 3, help="Number of chunks to retrieve per method")
    score_threshold = st.slider("Similarity threshold", 0.0, 1.0, 0.2, 0.05,
                                help="Minimum similarity score to keep a chunk (similarity method only)")

    st.divider()

    st.markdown("**Chunking methods**")
    for key, (color, label) in CHUNKING_COLORS.items():
        st.markdown(
            f'<span class="badge" style="background:{color}; font-size:.72rem;">{label}</span>',
            unsafe_allow_html=True,
        )
    st.markdown("**Retrieval methods**")
    for key, (color, label) in RETRIEVAL_COLORS.items():
        st.markdown(
            f'<span class="badge" style="background:{color}; font-size:.72rem;">{label}</span>',
            unsafe_allow_html=True,
        )

    st.divider()
    st.caption("3 chunking x 2 retrieval = 6 combinations compared side by side.")

# --- Header ---
st.markdown(
    """
    <div style="margin-bottom:.2rem;">
        <span style="font-size:1.6rem;font-weight:700;color:#1e293b;">AI Season RAG Comparison</span>
    </div>
    <p style="color:#475569;font-size:.95rem;margin-top:0;max-width:680px;">
        Compare <strong>3 chunking strategies</strong> paired with <strong>2 retrieval techniques</strong> —
        all 6 combinations shown side by side for a single query.
        AI Season is a live, online AI Agents bootcamp (6 weeks, 18 sessions).
    </p>
    """,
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
    '<span style="font-size:.82rem;color:#64748b;font-weight:500;">Try a sample:</span>',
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
        f'<div class="section-bar"><span class="icon">&#9654;</span> Results for: "{question}"</div>',
        unsafe_allow_html=True,
    )

    for chunking in ["semantic", "sentence", "structure"]:
        chunk_color, chunk_label = CHUNKING_COLORS[chunking]
        st.markdown(
            f'<div style="margin:1rem 0 .4rem 0;">'
            f'<span class="badge" style="background:{chunk_color};font-size:.82rem;padding:.2rem .7rem;">'
            f'{chunk_label} Chunking</span></div>',
            unsafe_allow_html=True,
        )
        col1, col2 = st.columns(2)
        for retrieval, col in zip(["similarity", "reranking"], [col1, col2]):
            with col:
                render_card(chunking, retrieval, results[(chunking, retrieval)])

    st.success("Comparison complete — scan the cards above to see how each combination performs.")

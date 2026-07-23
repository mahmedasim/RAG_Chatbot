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

# Import numbered modules via importlib (Python can't import names starting with digits)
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


# =============================================================================
# Helper functions
# =============================================================================

def use_mock():
    """Check if mock mode is active (no Groq key)."""
    key = os.getenv("GROQ_API_KEY", "").strip()
    provider = os.getenv("LLM_PROVIDER", "mock").strip().lower()
    return provider == "mock" or not key or key == "your_groq_key_here"


def build_vectorstores(text):
    """
    Build 3 separate Chroma vector stores — one per chunking method.
    Returns dict: {method_name: Chroma vectorstore}
    """
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    stores = {}

    # Method 1: Semantic chunking
    semantic_docs = semantic_chunking(text, source_name="aiseason_document.txt")
    stores["semantic"] = Chroma.from_documents(
        documents=semantic_docs,
        embedding=embeddings,
        collection_metadata={"hnsw:space": "cosine"},
    )

    # Method 2: Sentence-based chunking
    sentence_docs = sentence_chunking(text, source_name="aiseason_document.txt")
    stores["sentence"] = Chroma.from_documents(
        documents=sentence_docs,
        embedding=embeddings,
        collection_metadata={"hnsw:space": "cosine"},
    )

    # Method 3: Structure-aware chunking
    structure_docs = structure_aware_chunking(text, source_name="aiseason_document.txt")
    stores["structure"] = Chroma.from_documents(
        documents=structure_docs,
        embedding=embeddings,
        collection_metadata={"hnsw:space": "cosine"},
    )

    return stores


def retrieve_and_answer(stores, question, top_k=3):
    """
    For each chunking method × retrieval method = 6 combinations,
    retrieve chunks and generate an answer.
    Returns dict: {(chunking, retrieval): {"docs": [...], "answer": str}}
    """
    results = {}
    retrieval_methods = ["similarity", "reranking"]
    chunking_methods = ["semantic", "sentence", "structure"]

    for chunking in chunking_methods:
        vectorstore = stores[chunking]

        for retrieval in retrieval_methods:
            # Retrieve chunks
            if retrieval == "similarity":
                docs = similarity_threshold_search(
                    vectorstore, question, top_k=top_k, score_threshold=0.2
                )
            else:
                docs = reranking_retrieval(
                    vectorstore, question, initial_k=10, final_k=top_k
                )

            # If no docs above threshold, fall back to basic retrieval
            if not docs:
                docs = vectorstore.as_retriever(search_kwargs={"k": top_k}).invoke(question)

            # Build context and generate answer
            context = "\n".join([f"- {d.page_content}" for d in docs])
            prompt = f"""Answer this question using ONLY the context below.

Context:
{context}

Question: {question}

RULES: If the answer is not in the context, say "Not found in the provided documents."
Do not hallucinate or make up information. Be concise.
"""

            if use_mock():
                # Mock: show a summary of retrieved content
                if docs:
                    answer = f"[MOCK] Based on {len(docs)} retrieved chunks: {docs[0].page_content[:300]}..."
                else:
                    answer = "[MOCK] No relevant documents found."
            else:
                llm = ChatGroq(
                    model=os.getenv("GROQ_MODEL", "llama-3.1-8b-instant"),
                    temperature=0.2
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
            }

    return results


# =============================================================================
# Streamlit UI
# =============================================================================

st.set_page_config(page_title="AI Season RAG Comparison", layout="wide")
st.title("AI Season RAG Comparison Chatbot")
st.caption("Compare 3 chunking methods × 2 retrieval techniques = 6 combinations")

# Sidebar
with st.sidebar:
    st.header("Settings")
    st.write("LLM:", "mock" if use_mock() else "groq")
    top_k = st.slider("Top-K results", 1, 5, 3)
    st.markdown("---")
    st.markdown("**Chunking Methods:**")
    st.markdown("1. Semantic (embedding similarity)")
    st.markdown("2. Sentence-based (window)")
    st.markdown("3. Structure-aware (sections)")
    st.markdown("---")
    st.markdown("**Retrieval Methods:**")
    st.markdown("1. Similarity-threshold")
    st.markdown("2. Reranking (BM25-assisted)")

# Load knowledge base
if not os.path.exists(KNOWLEDGE_BASE):
    st.error(f"Knowledge base not found: {KNOWLEDGE_BASE}")
    st.stop()

text = open(KNOWLEDGE_BASE, encoding="utf-8").read()
st.info(f"Knowledge base loaded: {len(text):,} characters")

# Build vector stores (cached so it only runs once per session)
if "stores" not in st.session_state:
    with st.spinner("Building vector stores (3 chunking methods)... (first run takes ~1 min)"):
        st.session_state.stores = build_vectorstores(text)
    # Show chunk counts
    for name, store in st.session_state.stores.items():
        chunk_count = len(store.get()["ids"])
        st.success(f"{name} chunking: {chunk_count} chunks indexed")

# Query input
st.markdown("---")
if "question" not in st.session_state:
    st.session_state.question = "How much does AI Season cost and is there a discount?"
question = st.text_input(
    "Ask a question about AI Season:",
    value=st.session_state.question,
    key="question_input",
)

# Sample queries
st.markdown("**Sample queries:**")
sample_queries = [
    "How much does AI Season cost and is there a discount?",
    "Who founded AI Season and what university did they attend?",
    "What are the five curriculum pillars of AI Season?",
    "How does AI Season compare to PIAIC?",
    "When does Cohort 01 start and end?",
    "What is the difference between LangChain and LangGraph?",
]
cols = st.columns(3)
for i, sq in enumerate(sample_queries):
    with cols[i % 3]:
        if st.button(sq, key=f"sample_{i}"):
            st.session_state.question = sq
            st.rerun()

# Run comparison
if st.button("Compare All 6 Methods", type="primary"):
    with st.spinner("Running all 6 chunking-retrieval combinations..."):
        results = retrieve_and_answer(st.session_state.stores, question, top_k)

    # Display results in a 3×2 grid
    chunking_labels = {
        "semantic": "Semantic Chunking",
        "sentence": "Sentence-Based Chunking",
        "structure": "Structure-Aware Chunking",
    }
    retrieval_labels = {
        "similarity": "Similarity-Threshold",
        "reranking": "Reranking (BM25-assisted)",
    }

    for chunking in ["semantic", "sentence", "structure"]:
        st.markdown(f"### {chunking_labels[chunking]}")
        col1, col2 = st.columns(2)

        for retrieval, col in zip(["similarity", "reranking"], [col1, col2]):
            key = (chunking, retrieval)
            data = results[key]

            with col:
                st.markdown(f"**{retrieval_labels[retrieval]}**")

                # Answer
                st.markdown("**Answer:**")
                st.write(data["answer"])

                # Context info
                st.caption(f"Context: {data['context_length']} chars from {len(data['docs'])} chunks")

                # Expandable: show retrieved chunks
                with st.expander(f"View {len(data['docs'])} retrieved chunks"):
                    for i, doc in enumerate(data["docs"], 1):
                        score_info = ""
                        if "similarity_score" in doc.metadata:
                            score_info = f" (score={doc.metadata['similarity_score']})"
                        elif "combined_score" in doc.metadata:
                            score_info = f" (combined={doc.metadata['combined_score']}, vec={doc.metadata['vector_score']}, bm25={doc.metadata['bm25_score']})"
                        st.markdown(f"**Chunk {i}{score_info}:**")
                        st.text(doc.page_content[:500])
                        st.divider()

        st.markdown("---")

    st.success("Comparison complete! Notice how different chunking-retrieval combinations surface different information.")

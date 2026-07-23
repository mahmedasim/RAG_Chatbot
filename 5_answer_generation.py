"""
Answer Generation — retrieve chunks, build prompt, call Groq (or mock fallback).
Uses ChatGroq when GROQ_API_KEY is set; falls back to a canned response in mock mode.

Run: python 5_answer_generation.py
"""
import os

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings

load_dotenv()

PERSIST_DIR = "db/chroma_db"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

embedding_model = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)

db = Chroma(
    persist_directory=PERSIST_DIR,
    embedding_function=embedding_model,
    collection_metadata={"hnsw:space": "cosine"},
)

query = "How much does AI Season cost?"

retriever = db.as_retriever(search_kwargs={"k": 3})
relevant_docs = retriever.invoke(query)

print(f"User Query: {query}\n")
print("--- Context ---")
for i, doc in enumerate(relevant_docs, 1):
    print(f"Document {i}:\n{doc.page_content}\n")

# Build the prompt with strict answer rules
combined_input = f"""Based on the following documents, please answer this question: {query}

Documents:
{chr(10).join([f"- {doc.page_content}" for doc in relevant_docs])}

IMPORTANT RULES:
- Answer using ONLY the documents above.
- If the answer is not in the provided documents, respond exactly:
  "Not found in the provided documents."
- Do not make up or hallucinate information that is not in the documents.
- Be concise and cite specific details from the documents.
"""

print("--- Prompt sent to LLM ---")
print(combined_input)
print("-" * 60)

# System message enforces grounding — LLM must only use retrieved context
messages = [
    SystemMessage(content=(
        "You are a helpful assistant that answers questions about AI Season "
        "based ONLY on the provided context. If the context does not contain "
        "the answer, you must say 'Not found in the provided documents.' "
        "Never hallucinate or make up information."
    )),
    HumanMessage(content=combined_input),
]


def use_mock_llm():
    """Check if we should use mock mode (no Groq key or provider set to mock)."""
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    provider = os.getenv("LLM_PROVIDER", "mock").strip().lower()
    return provider == "mock" or not api_key or api_key == "your_groq_key_here"


if use_mock_llm():
    print("\n[MOCK MODE] No Groq key — returning a simple demo answer.\n")
    snippet = relevant_docs[0].page_content[:200] if relevant_docs else ""
    answer = f"[MOCK LLM] Based on the retrieved documents about '{query}': {snippet}..."
else:
    model = ChatGroq(
        model=os.getenv("GROQ_MODEL", "llama-3.1-8b-instant"),
        temperature=0.2,
    )
    result = model.invoke(messages)
    answer = result.content

print("--- Generated Response ---")
print(answer)

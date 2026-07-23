# AI Season RAG Comparison Chatbot

A complete RAG (Retrieval-Augmented Generation) chatbot that compares **3 chunking methods** × **2 retrieval techniques** = **6 combinations** side by side.

Built following the [AI Season Session 3 RAG reference style](https://github.com/AI-Season/Session-3-RAGS) — flat numbered Python scripts, LangChain wrappers, local HuggingFace embeddings, and ChatGroq with mock fallback.

---

## Architecture

```
aiseason-document.txt  (knowledge base)
        │
        ▼
  1_file_conversion.py  ──▶  docs/aiseason_document.txt
        │
        ▼
  2_ingestion_pipeline.py  ──▶  db/chroma_db/  (default vector store)
        │
        ├── 3_chunking_methods.py    (3 chunking strategies)
        ├── 4_retrieval_methods.py   (2 retrieval techniques)
        ├── 5_answer_generation.py   (LLM with mock fallback)
        ├── 6_full_rag_pipeline.py   (end-to-end single pipeline)
        │
        ▼
      app.py  (Streamlit — shows all 6 combinations)
```

---

## Chunking Methods

| # | Method | Strategy | When to use |
|---|--------|----------|-------------|
| 1 | **Semantic** | Groups sentences by embedding-similarity boundaries. Starts a new chunk when consecutive sentences diverge in meaning. | Best for topically coherent chunks regardless of length. |
| 2 | **Sentence-based** | Splits on sentence boundaries, then groups N sentences per chunk with overlap. | Predictable chunk sizes; good baseline. |
| 3 | **Structure-aware** | Splits along document's natural structure (=== section headers). Keeps each logical section intact. | Best when document has clear headings/sections. |

## Retrieval Techniques

| # | Technique | Strategy | When to use |
|---|-----------|----------|-------------|
| 1 | **Similarity-threshold** | Vector search that drops chunks below a configurable similarity score. | When you'd rather return fewer high-confidence results. |
| 2 | **Reranking** | Initial vector search (top 10) → BM25-assisted reranking → final top-k. | When keyword matching matters alongside semantics. |

---

## Setup

```bash
# 1. Clone and enter the project
cd task3

# 2. Create virtual environment
python -m venv .venv
source .venv/bin/activate  # Linux/Mac
# .venv\Scripts\activate   # Windows

# 3. Install dependencies
pip install -r requirements.txt

# 4. Copy and configure .env
cp .env.example .env
# Edit .env to add your Groq API key (optional — mock mode works without it)
```

### Optional: Groq API Key

Get a free key at https://console.groq.com and add it to `.env`:

```env
LLM_PROVIDER=groq
GROQ_API_KEY=gsk_your_key_here
GROQ_MODEL=llama-3.1-8b-instant
```

Without a key, the app runs in **mock mode** — it shows retrieved chunks but returns a template answer instead of a real LLM response.

---

## Run (in order)

```bash
# Step 1: Copy knowledge base to docs/
python 1_file_conversion.py

# Step 2: Build the default vector store (for standalone scripts)
python 2_ingestion_pipeline.py

# Step 3 (optional): Compare chunking methods standalone
python 3_chunking_methods.py

# Step 4 (optional): Compare retrieval methods standalone
python 4_retrieval_methods.py

# Step 5 (optional): Test answer generation
python 5_answer_generation.py

# Step 6 (optional): Run the full pipeline
python 6_full_rag_pipeline.py

# Step 7: Launch the Streamlit comparison app
streamlit run app.py
```

---

## File Overview

| File | Description |
|------|-------------|
| `1_file_conversion.py` | Copy/clean `aiseason-document.txt` into `docs/` |
| `2_ingestion_pipeline.py` | Load, chunk (CharacterTextSplitter), embed, store in Chroma |
| `3_chunking_methods.py` | 3 chunking strategies: semantic, sentence, structure-aware |
| `4_retrieval_methods.py` | 2 retrieval techniques: similarity-threshold, reranking |
| `5_answer_generation.py` | Retrieve + prompt + Groq/mock answer |
| `6_full_rag_pipeline.py` | End-to-end pipeline with source citations |
| `app.py` | Streamlit app — all 6 combinations side by side |
| `.env.example` | Config template (LLM_PROVIDER, GROQ_API_KEY, GROQ_MODEL) |
| `requirements.txt` | All dependencies |

---

## Troubleshooting

- **No vector store:** run `python 2_ingestion_pipeline.py` first
- **Slow first run:** embedding model downloads once (~80 MB)
- **Groq errors:** set `LLM_PROVIDER=mock` in `.env`
- **Re-index:** delete `db/chroma_db` and run ingestion again
- **Import error on app.py:** make sure you're in the project root and the virtualenv is active

---

## Tech Stack

- **Embeddings:** HuggingFaceEmbeddings (local, free, `all-MiniLM-L6-v2`)
- **Vector DB:** Chroma (persisted locally)
- **LLM:** ChatGroq (Groq API) with mock fallback
- **Frameworks:** LangChain, LangChain-Chroma, LangChain-HuggingFace
- **UI:** Streamlit

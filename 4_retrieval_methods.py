"""
Two Retrieval Methods — Similarity-Threshold Search and Reranking-Based Retrieval.
Each method is a standalone function that takes a vectorstore and query, then
returns the most relevant chunks using its respective strategy.

Run: python 4_retrieval_methods.py
"""
import os
import numpy as np
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings

load_dotenv()

PERSIST_DIR = "db/chroma_db"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


# =============================================================================
# METHOD 1: Similarity-Threshold Search
# =============================================================================
# Strategy: Do a vector similarity search but only return chunks whose
# similarity score is above a configurable threshold. This drops weak matches
# instead of always returning the top-k regardless of quality.
# Useful when you'd rather return fewer, higher-confidence results than
# include irrelevant chunks that dilute the LLM's context.
# =============================================================================

def similarity_threshold_search(vectorstore, query, top_k=10, score_threshold=0.3):
    """
    Vector similarity search that only returns chunks above a threshold.

    Args:
        vectorstore: Chroma vector store
        query: User query string
        top_k: Maximum number of candidates to fetch
        score_threshold: Minimum similarity score (0-1) to keep a chunk

    Returns:
        List of LangChain Document objects above threshold
    """
    print(f"\n[Similarity-Threshold] Query: '{query}'")
    print(f"  Parameters: top_k={top_k}, threshold={score_threshold}")

    # Use Chroma's similarity_search_with_score to get documents AND their scores
    # score is cosine distance — lower is more similar (0 = identical, 2 = opposite)
    # We convert: similarity = 1 - (distance / 2) to get a 0-1 similarity score
    results = vectorstore.similarity_search_with_score(query, k=top_k)

    print(f"  Fetched {len(results)} candidates from vector store")

    # Filter by threshold
    filtered = []
    for doc, distance in results:
        # Convert cosine distance to similarity score (0 to 1)
        similarity = 1 - (distance / 2)
        if similarity >= score_threshold:
            doc.metadata["similarity_score"] = round(similarity, 4)
            filtered.append(doc)

    print(f"  Kept {len(filtered)} chunks above threshold {score_threshold}")

    if not filtered:
        print("  WARNING: No chunks above threshold — query may be out of scope")

    return filtered


# =============================================================================
# METHOD 2: Reranking-Based Retrieval
# =============================================================================
# Strategy: Do an initial vector similarity search to get a larger candidate
# pool (e.g., top 10), then rerank using a cross-encoder or BM25-assisted
# scoring to get the final top-k.
#
# Since cross-encoder reranker models may not be available locally, we use
# a BM25-assisted reranking approach:
# 1. Get top-N candidates via vector search
# 2. Score each candidate with BM25 keyword overlap against the query
# 3. Combine vector similarity score + BM25 score (weighted average)
# 4. Return top-k by combined score
# =============================================================================

def reranking_retrieval(vectorstore, query, initial_k=10, final_k=3, vector_weight=0.6):
    """
    Rerank vector search candidates using BM25-assisted scoring.

    Steps:
    1. Vector search to get initial candidates (initial_k)
    2. BM25 keyword scoring on those candidates
    3. Weighted combination of vector similarity + BM25 score
    4. Return top final_k by combined score

    Args:
        vectorstore: Chroma vector store
        query: User query string
        initial_k: Number of candidates to fetch initially
        final_k: Number of results to return after reranking
        vector_weight: Weight for vector score (1 - vector_weight = BM25 weight)

    Returns:
        List of LangChain Document objects, reranked
    """
    print(f"\n[Reranking Retrieval] Query: '{query}'")
    print(f"  Parameters: initial_k={initial_k}, final_k={final_k}, vector_weight={vector_weight}")

    # Step 1: Vector search to get candidates
    results_with_scores = vectorstore.similarity_search_with_score(query, k=initial_k)
    candidates = [(doc, 1 - (dist / 2)) for doc, dist in results_with_scores]  # convert to similarity
    print(f"  Fetched {len(candidates)} candidates via vector search")

    if not candidates:
        return []

    # Step 2: BM25 keyword scoring on candidates
    # Tokenize query and each candidate for BM25 scoring
    query_tokens = query.lower().split()

    bm25_scores = []
    for doc, vec_score in candidates:
        # Simple BM25-inspired scoring: count query term frequency in document
        doc_tokens = doc.page_content.lower().split()
        doc_len = len(doc_tokens) if doc_tokens else 1

        score = 0.0
        for term in query_tokens:
            # Term frequency with length normalization (simplified BM25)
            tf = doc_tokens.count(term)
            # BM25-like scoring: TF / (TF + k1 * (1 - b + b * dl/avgdl))
            # Using k1=1.5, b=0.75 as standard BM25 parameters
            k1 = 1.5
            b = 0.75
            avgdl = 100  # rough average document length in tokens
            normalized_tf = (tf * (k1 + 1)) / (tf + k1 * (1 - b + b * doc_len / avgdl))
            score += normalized_tf

        # Normalize BM25 score to 0-1 range (rough normalization)
        bm25_normalized = min(score / max(len(query_tokens), 1), 1.0)
        bm25_scores.append(bm25_normalized)

    # Step 3: Combine scores (weighted average)
    combined_scores = []
    for i, (doc, vec_score) in enumerate(candidates):
        bm25_score = bm25_scores[i]
        combined = vector_weight * vec_score + (1 - vector_weight) * bm25_score
        combined_scores.append((doc, combined, vec_score, bm25_score))

    # Sort by combined score (descending)
    combined_scores.sort(key=lambda x: x[1], reverse=True)

    # Step 4: Return top-k
    reranked = []
    for doc, combined, vec_score, bm25_score in combined_scores[:final_k]:
        doc.metadata["combined_score"] = round(combined, 4)
        doc.metadata["vector_score"] = round(vec_score, 4)
        doc.metadata["bm25_score"] = round(bm25_score, 4)
        reranked.append(doc)

    print(f"  Reranked to top {len(reranked)} results")

    return reranked


# =============================================================================
# Demo: Compare both retrieval methods
# =============================================================================

def main():
    print("=== Retrieval Methods Comparison ===\n")

    # Check if vector store exists
    if not os.path.exists(PERSIST_DIR):
        print(f"ERROR: Vector store not found at {PERSIST_DIR}")
        print("Run 2_ingestion_pipeline.py first.")
        return

    # Load vector store
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    vectorstore = Chroma(
        persist_directory=PERSIST_DIR,
        embedding_function=embeddings,
        collection_metadata={"hnsw:space": "cosine"},
    )
    print(f"Loaded vector store ({vectorstore._collection.count()} chunks)\n")

    # Test queries from the knowledge base
    queries = [
        "How much does AI Season cost?",
        "Who founded AI Season?",
        "What are the curriculum pillars?",
    ]

    for query in queries:
        print("=" * 60)

        # Method 1: Similarity threshold
        print("\n--- Method 1: Similarity-Threshold ---")
        threshold_docs = similarity_threshold_search(vectorstore, query, top_k=5, score_threshold=0.3)
        for i, doc in enumerate(threshold_docs, 1):
            score = doc.metadata.get("similarity_score", "N/A")
            print(f"  [{i}] (score={score}) {doc.page_content[:120]}...")

        # Method 2: Reranking
        print("\n--- Method 2: Reranking ---")
        reranked_docs = reranking_retrieval(vectorstore, query, initial_k=10, final_k=3)
        for i, doc in enumerate(reranked_docs, 1):
            combined = doc.metadata.get("combined_score", "N/A")
            vec = doc.metadata.get("vector_score", "N/A")
            bm25 = doc.metadata.get("bm25_score", "N/A")
            print(f"  [{i}] (combined={combined}, vec={vec}, bm25={bm25}) {doc.page_content[:120]}...")

    print("\n" + "=" * 60)
    print("Done. Notice how reranking can surface different results than pure similarity.")


if __name__ == "__main__":
    main()

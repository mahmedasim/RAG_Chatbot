"""
Three Chunking Methods — Semantic, Sentence-based, and Document-Structure-Aware.
Each method is a standalone function that takes raw text and returns a list of
LangChain Document objects with appropriate metadata.

Run: python 3_chunking_methods.py
"""
import re
import numpy as np
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


# =============================================================================
# METHOD 1: Semantic Chunking
# =============================================================================
# Strategy: Split text into sentences, compute embeddings for each sentence,
# then group sentences whose cosine similarity is above a threshold into the
# same chunk. When similarity drops, start a new chunk.
# This ensures topically-related sentences stay together regardless of length.
# =============================================================================

def semantic_chunking(text, similarity_threshold=0.5, source_name="knowledge.txt"):
    """
    Group sentences by embedding-similarity boundaries.

    Steps:
    1. Split text into sentences
    2. Embed each sentence using HuggingFace
    3. Compute cosine similarity between consecutive sentences
    4. When similarity drops below threshold, start a new chunk

    Args:
        text: Raw document text
        similarity_threshold: Min cosine similarity to keep sentences in same chunk
        source_name: Metadata source name

    Returns:
        List of LangChain Document objects
    """
    print("\n[Semantic Chunking] Splitting into sentences...")

    # Step 1: Split into sentences using regex
    sentences = re.split(r'(?<=[.!?])\s+', text)
    sentences = [s.strip() for s in sentences if s.strip()]
    print(f"  Found {len(sentences)} sentences")

    if len(sentences) <= 1:
        return [Document(page_content=text, metadata={"source": source_name, "chunk_method": "semantic"})]

    # Step 2: Embed all sentences at once (batch for efficiency)
    print("  Embedding sentences...")
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    sentence_embeddings = embeddings.embed_documents(sentences)

    # Step 3: Compute cosine similarity between consecutive sentences
    # and group into chunks based on similarity threshold
    chunks = []
    current_group = [sentences[0]]

    for i in range(1, len(sentences)):
        # Cosine similarity between consecutive sentence embeddings
        vec_a = np.array(sentence_embeddings[i - 1])
        vec_b = np.array(sentence_embeddings[i])
        similarity = np.dot(vec_a, vec_b) / (np.linalg.norm(vec_a) * np.linalg.norm(vec_b))

        if similarity >= similarity_threshold:
            # Similar enough — keep in the same chunk
            current_group.append(sentences[i])
        else:
            # Different topic — flush current group as a chunk, start new one
            chunks.append(" ".join(current_group))
            current_group = [sentences[i]]

    # Don't forget the last group
    if current_group:
        chunks.append(" ".join(current_group))

    print(f"  Created {len(chunks)} semantic chunks (threshold={similarity_threshold})")

    return [
        Document(
            page_content=chunk,
            metadata={"source": source_name, "chunk_method": "semantic", "chunk_index": i}
        )
        for i, chunk in enumerate(chunks)
    ]


# =============================================================================
# METHOD 2: Sentence-Based Chunking
# =============================================================================
# Strategy: Split on sentence boundaries, then group N sentences per chunk
# with optional overlap. This is a window-based approach that preserves
# sentence integrity while controlling chunk size.
# =============================================================================

def sentence_chunking(text, sentences_per_chunk=5, overlap=1, source_name="knowledge.txt"):
    """
    Split text into sentences, then group into windows of N sentences with overlap.

    Args:
        text: Raw document text
        sentences_per_chunk: Number of sentences per chunk (window size)
        overlap: Number of overlapping sentences between consecutive chunks
        source_name: Metadata source name

    Returns:
        List of LangChain Document objects
    """
    print("\n[Sentence Chunking] Splitting into sentences...")

    # Split on sentence boundaries (period/question mark/exclamation followed by space)
    sentences = re.split(r'(?<=[.!?])\s+', text)
    sentences = [s.strip() for s in sentences if s.strip()]
    print(f"  Found {len(sentences)} sentences")
    print(f"  Window size: {sentences_per_chunk} sentences, overlap: {overlap}")

    # Group sentences into windows with overlap
    chunks = []
    start = 0
    while start < len(sentences):
        end = min(start + sentences_per_chunk, len(sentences))
        chunk_text = " ".join(sentences[start:end])
        chunks.append(chunk_text)
        # Move start forward, accounting for overlap
        start += sentences_per_chunk - overlap

    print(f"  Created {len(chunks)} sentence-based chunks")

    return [
        Document(
            page_content=chunk,
            metadata={
                "source": source_name,
                "chunk_method": "sentence",
                "chunk_index": i,
                "sentences_per_chunk": sentences_per_chunk,
                "overlap": overlap
            }
        )
        for i, chunk in enumerate(chunks)
    ]


# =============================================================================
# METHOD 3: Document-Structure-Aware Chunking
# =============================================================================
# Strategy: Split along the document's natural structure (headings/sections).
# The AI Season document uses "====" lines as section headers. This method
# identifies structural boundaries and keeps each logical section intact,
# similar to a "balanced chunk" approach that respects document organization.
# =============================================================================

def structure_aware_chunking(text, source_name="knowledge.txt"):
    """
    Split along document's natural structure (headings/sections).

    Steps:
    1. Identify section headers (lines with ===, ---, or # patterns)
    2. Split text at these boundaries
    3. Keep each section as a chunk (or split very large sections further)

    Args:
        text: Raw document text
        source_name: Metadata source name

    Returns:
        List of LangChain Document objects
    """
    print("\n[Structure-Aware Chunking] Detecting document structure...")

    lines = text.split("\n")

    # Identify structural boundaries: lines that are all ===, ---, or start with #
    section_pattern = re.compile(r'^(={3,}|-{3,}|#{1,3}\s)')

    sections = []
    current_section_lines = []
    current_header = "Introduction"

    for line in lines:
        if section_pattern.match(line.strip()):
            # Found a structural boundary — flush current section
            if current_section_lines:
                section_text = "\n".join(current_section_lines).strip()
                if section_text:
                    sections.append((current_header, section_text))
            # Start new section with this header line
            current_header = line.strip().replace("=", "").replace("-", "").replace("#", "").strip()
            current_section_lines = [line]
        else:
            current_section_lines.append(line)

    # Flush last section
    if current_section_lines:
        section_text = "\n".join(current_section_lines).strip()
        if section_text:
            sections.append((current_header, section_text))

    print(f"  Detected {len(sections)} sections from document structure")

    # For very large sections, split them further using RecursiveCharacterTextSplitter
    # to keep chunks manageable (max ~1500 chars per chunk)
    chunks = []
    max_section_size = 1500

    for header, section_text in sections:
        if len(section_text) <= max_section_size:
            # Section fits in one chunk — keep it intact
            chunks.append(section_text)
        else:
            # Section is too large — split it but try to respect paragraph boundaries
            splitter = RecursiveCharacterTextSplitter(
                separators=["\n\n", "\n", ". ", " "],
                chunk_size=max_section_size,
                chunk_overlap=100,
            )
            sub_chunks = splitter.split_text(section_text)
            chunks.extend(sub_chunks)

    print(f"  Created {len(chunks)} structure-aware chunks (max size: {max_section_size} chars)")

    return [
        Document(
            page_content=chunk,
            metadata={
                "source": source_name,
                "chunk_method": "structure_aware",
                "chunk_index": i,
            }
        )
        for i, chunk in enumerate(chunks)
    ]


# =============================================================================
# Demo: Compare all three chunking methods on the AI Season document
# =============================================================================

def main():
    from pathlib import Path

    print("=== Chunking Methods Comparison ===\n")

    # Load the knowledge base
    doc_path = Path("aiseason-document.txt")
    if not doc_path.exists():
        print(f"ERROR: {doc_path} not found.")
        return

    text = doc_path.read_text(encoding="utf-8")
    print(f"Loaded document: {len(text)} characters\n")

    # Run all three chunking methods
    print("=" * 60)
    semantic_chunks = semantic_chunking(text)
    print("=" * 60)
    sentence_chunks = sentence_chunking(text)
    print("=" * 60)
    structure_chunks = structure_aware_chunking(text)
    print("=" * 60)

    # Summary comparison
    print("\n=== Summary ===")
    print(f"  Semantic chunking:       {len(semantic_chunks)} chunks")
    print(f"  Sentence chunking:       {len(sentence_chunks)} chunks")
    print(f"  Structure-aware chunking: {len(structure_chunks)} chunks")

    # Show sample chunks from each method
    for name, chunks in [("Semantic", semantic_chunks), ("Sentence", sentence_chunks), ("Structure", structure_chunks)]:
        print(f"\n--- {name} Chunking: First Chunk ---")
        print(f"  Length: {len(chunks[0].page_content)} chars")
        print(f"  Preview: {chunks[0].page_content[:200]}...")


if __name__ == "__main__":
    main()

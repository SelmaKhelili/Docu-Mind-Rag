"""
rag.py — the core RAG engine
Handles: chunking pages into passages, embedding them, cosine similarity search
No external vector DB needed — pure numpy in memory
"""
import numpy as np
from sentence_transformers import SentenceTransformer
from typing import Optional

# Load embedding model once at startup
# all-MiniLM-L6-v2 is small (80MB), fast, and great for semantic search
print("Loading embedding model...")
embedder = SentenceTransformer("all-MiniLM-L6-v2")
print("Embedding model ready.")

# In-memory document store
# Structure: { doc_id: { "filename": str, "chunks": [...], "embeddings": np.array } }
documents: dict[str, dict] = {}


def chunk_pages(pages: list[dict], chunk_size: int = 300, overlap: int = 50) -> list[dict]:
    """
    Split pages into overlapping word-level chunks.
    Overlap ensures context isn't lost at chunk boundaries.
    Each chunk keeps track of its source page number.
    """
    chunks = []
    for page in pages:
        words = page["text"].split()
        start = 0
        while start < len(words):
            end = min(start + chunk_size, len(words))
            chunk_text = " ".join(words[start:end])
            chunks.append({
                "text": chunk_text,
                "page": page["page"],
                "source": page["source"],
            })
            if end == len(words):
                break
            start += chunk_size - overlap  # slide with overlap
    return chunks


def add_document(doc_id: str, filename: str, pages: list[dict]):
    """Chunk a document and embed all chunks. Stored in memory."""
    chunks = chunk_pages(pages)
    if not chunks:
        return 0
    texts = [c["text"] for c in chunks]
    embeddings = embedder.encode(texts, show_progress_bar=False, batch_size=32)
    documents[doc_id] = {
        "filename": filename,
        "chunks": chunks,
        "embeddings": embeddings,
    }
    return len(chunks)


def remove_document(doc_id: str):
    documents.pop(doc_id, None)


def get_document_ids() -> list[str]:
    return list(documents.keys())


def retrieve(query: str, doc_ids: Optional[list[str]], top_k: int = 5) -> list[dict]:
    """
    Semantic search over specified docs (or all if doc_ids is None).
    Returns top_k most relevant chunks with their similarity scores.
    
    This is the heart of RAG — we embed the query, then find chunks
    whose embeddings are closest in vector space (cosine similarity).
    """
    if not documents:
        return []

    # Which docs to search
    search_ids = doc_ids if doc_ids else list(documents.keys())
    search_ids = [d for d in search_ids if d in documents]
    if not search_ids:
        return []

    # Embed the query
    query_embedding = embedder.encode([query], show_progress_bar=False)[0]

    all_chunks = []
    all_embeddings = []

    for doc_id in search_ids:
        doc = documents[doc_id]
        for chunk, emb in zip(doc["chunks"], doc["embeddings"]):
            all_chunks.append({**chunk, "doc_id": doc_id, "filename": doc["filename"]})
            all_embeddings.append(emb)

    if not all_embeddings:
        return []

    # Cosine similarity: dot product of normalized vectors
    matrix = np.array(all_embeddings)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1, norms)
    matrix_norm = matrix / norms

    q_norm = query_embedding / (np.linalg.norm(query_embedding) or 1)
    scores = matrix_norm @ q_norm

    # Get top_k indices
    top_indices = np.argsort(scores)[::-1][:top_k]

    results = []
    for idx in top_indices:
        results.append({
            **all_chunks[idx],
            "score": float(scores[idx]),
        })

    return results


def list_documents() -> list[dict]:
    return [
        {
            "doc_id": doc_id,
            "filename": doc["filename"],
            "chunk_count": len(doc["chunks"]),
        }
        for doc_id, doc in documents.items()
    ]

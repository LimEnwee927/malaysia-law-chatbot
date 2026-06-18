"""
rag.py — Malaysia Legal Documents RAG System
Retrieval-Augmented Generation using fastembed (ONNX) + FAISS.
"""

import os
import re
import json
import numpy as np
import faiss
from pypdf import PdfReader
from fastembed import TextEmbedding


# =============================================================================
# SECTION 1: EMBEDDING MODEL
# -----------------------------------------------------------------------------
# BAAI/bge-small-en-v1.5 — purpose-built for retrieval, outperforms MiniLM
# on domain-specific text. Same ONNX runtime via fastembed, ~130MB.
# =============================================================================
EMBEDDING_MODEL_NAME = "BAAI/bge-small-en-v1.5"

print(f"[RAG] Loading embedding model '{EMBEDDING_MODEL_NAME}'...")
_embedder = TextEmbedding(EMBEDDING_MODEL_NAME)
print("[RAG] Embedding model ready.")


# =============================================================================
# SECTION 2: CONFIGURATION
# =============================================================================
MAX_CHUNK_WORDS      = 200   # max words per chunk; keeps one section per chunk
CHUNK_OVERLAP        = 30    # overlap when sub-splitting large sections
SIMILARITY_THRESHOLD = 0.55  # L2 distance cutoff; chunks above this are discarded
DOCS_FILE            = "legal_docs.json"
INDEX_FILE           = "legal_index.faiss"

# Matches "Section 14", "Section 14A", "SECTION 14" etc.
SECTION_RE = re.compile(r'(?=(?:Section|SECTION)\s+\d+[A-Z]?\b)', re.IGNORECASE)


# =============================================================================
# SECTION 3: IN-MEMORY STORE
# =============================================================================
documents: list[dict] = []
index = None


# =============================================================================
# SECTION 4: EMBEDDING
# =============================================================================
def get_embedding(text: str) -> np.ndarray:
    vector = np.array(list(_embedder.embed([text]))[0])
    return vector.astype("float32")


# =============================================================================
# SECTION 5: SAVE & LOAD
# =============================================================================
def save_rag() -> None:
    with open(DOCS_FILE, "w", encoding="utf-8") as f:
        json.dump(documents, f, indent=2, ensure_ascii=False)
    faiss.write_index(index, INDEX_FILE)
    print(f"[RAG] Saved {len(documents)} chunks to disk.")


def load_rag(pdf_dir: str = "legal_documents") -> None:
    global documents, index

    if os.path.exists(DOCS_FILE) and os.path.exists(INDEX_FILE):
        with open(DOCS_FILE, "r", encoding="utf-8") as f:
            documents = json.load(f)
        index = faiss.read_index(INDEX_FILE)
        print(f"[RAG] Loaded {len(documents)} chunks from disk. Ready.")
    else:
        if not os.path.isdir(pdf_dir):
            raise FileNotFoundError(
                f"Directory '{pdf_dir}' not found. "
                "Place your legal PDF files there and try again."
            )
        pdfs = sorted([
            os.path.join(pdf_dir, f)
            for f in os.listdir(pdf_dir)
            if f.lower().endswith(".pdf")
        ])
        if not pdfs:
            raise FileNotFoundError(f"No PDF files found in '{pdf_dir}'.")

        print(f"[RAG] No saved index found. Ingesting {len(pdfs)} PDF(s)...")
        for pdf in pdfs:
            print(f"[RAG]   → {os.path.basename(pdf)}")
            ingest_pdf(pdf)

        # Build the index once after ALL PDFs are ingested
        _build_and_save_index()
        print(f"[RAG] Ingestion complete. {len(documents)} chunks indexed.")


# =============================================================================
# SECTION 6: PDF READING
# =============================================================================
def _read_pdf(filepath: str) -> str:
    reader = PdfReader(filepath)
    pages = []
    for page in reader.pages:
        text = page.extract_text()
        if text:
            pages.append(text)
    return "\n".join(pages)


# =============================================================================
# SECTION 7: SECTION-BASED CHUNKING
# -----------------------------------------------------------------------------
# Splits on "Section N" boundaries so each chunk contains one legal section.
# Sub-splits only when a section exceeds MAX_CHUNK_WORDS.
# Falls back to sliding window if no section markers are found.
# =============================================================================
def _chunk_text(text: str, source: str) -> list[dict]:
    sections = SECTION_RE.split(text)
    chunks = []

    for section in sections:
        section = section.strip()
        if not section:
            continue

        words = section.split()
        if len(words) < 15:
            continue

        if len(words) <= MAX_CHUNK_WORDS:
            chunks.append({"text": section, "source": source})
        else:
            # Section too long — sub-split with sliding window
            step = MAX_CHUNK_WORDS - CHUNK_OVERLAP
            for i in range(0, len(words), step):
                window = words[i: i + MAX_CHUNK_WORDS]
                if len(window) >= 15:
                    chunks.append({"text": " ".join(window), "source": source})

    # Fallback: no Section markers found (e.g. preamble text)
    if not chunks:
        words = text.split()
        step = MAX_CHUNK_WORDS - CHUNK_OVERLAP
        for i in range(0, len(words), step):
            window = words[i: i + MAX_CHUNK_WORDS]
            if len(window) >= 15:
                chunks.append({"text": " ".join(window), "source": source})

    return chunks


# =============================================================================
# SECTION 8: INGESTION PIPELINE
# -----------------------------------------------------------------------------
# Two-phase approach:
#   Phase 1 — ingest_pdf(): read + chunk each PDF, accumulate in documents[]
#   Phase 2 — _build_and_save_index(): embed ALL documents in one batch,
#              build FAISS index once, save both to disk.
#
# Previously _add_chunks() reset the index on every PDF (bug) — only the last
# PDF's vectors were stored. This is now fixed.
# =============================================================================
def ingest_pdf(filepath: str) -> None:
    raw_text = _read_pdf(filepath)
    chunks   = _chunk_text(raw_text, source=filepath)
    documents.extend(chunks)
    print(f"[RAG]     {len(chunks)} chunks extracted.")


def _build_and_save_index() -> None:
    global index
    texts = [c["text"] for c in documents]
    print(f"[RAG] Embedding {len(texts)} chunks in batch...")
    embeddings = np.array(list(_embedder.embed(texts))).astype("float32")
    index = faiss.IndexFlatL2(embeddings.shape[1])
    index.add(embeddings)
    save_rag()


# =============================================================================
# SECTION 9: RETRIEVAL
# -----------------------------------------------------------------------------
# Embeds the user query, searches FAISS for top_k nearest chunks, then
# filters by SIMILARITY_THRESHOLD — discards chunks that are too distant
# (irrelevant) before passing context to the LLM.
# =============================================================================
def retrieve(query: str, top_k: int = 8) -> str:
    if index is None or len(documents) == 0:
        return ""

    query_vector = get_embedding(query)
    distances, indices = index.search(np.array([query_vector]), top_k)

    results = []
    for dist, i in zip(distances[0], indices[0]):
        if 0 <= i < len(documents) and dist < SIMILARITY_THRESHOLD:
            doc = documents[i]
            source_label = os.path.splitext(os.path.basename(doc['source']))[0]
            results.append(f"[Source: {source_label}]\n{doc['text']}")

    return "\n\n---\n\n".join(results)

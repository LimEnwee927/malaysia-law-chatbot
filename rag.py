"""
rag.py — Malaysia Penal Code RAG System
Retrieval-Augmented Generation using local sentence-transformers + FAISS.
No API key needed for embeddings — runs entirely on your machine.
"""

import os
import json
import numpy as np
import faiss
from pypdf import PdfReader
from fastembed import TextEmbedding


# =============================================================================
# SECTION 1: LOCAL EMBEDDING MODEL
# -----------------------------------------------------------------------------
# fastembed runs all-MiniLM-L6-v2 via ONNX Runtime — no PyTorch required.
# Downloads the ONNX model (~25MB) on first run and caches it.
# Produces identical embeddings to the sentence-transformers PyTorch version.
# =============================================================================
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

print(f"[RAG] Loading embedding model '{EMBEDDING_MODEL_NAME}'...")
_embedder = TextEmbedding(EMBEDDING_MODEL_NAME)
print("[RAG] Embedding model ready.")


# =============================================================================
# SECTION 2: CONFIGURATION
# -----------------------------------------------------------------------------
# CHUNK_SIZE    — words per chunk. 400 words ≈ 1-2 legal paragraphs.
# CHUNK_OVERLAP — words shared between consecutive chunks so sentences are
#                 never cut in half at a boundary.
# DOCS_FILE     — JSON file storing chunk texts (human-readable).
# INDEX_FILE    — Binary FAISS index file storing the vectors.
#
# Both files together = the saved knowledge base. Delete them to force a
# full re-ingestion of the PDF (e.g. after updating the PDF).
# =============================================================================
CHUNK_SIZE    = 400
CHUNK_OVERLAP = 80
DOCS_FILE     = "legal_docs.json"
INDEX_FILE    = "legal_index.faiss"


# =============================================================================
# SECTION 3: IN-MEMORY STORE
# -----------------------------------------------------------------------------
# `documents` — list of {"text": "...", "source": "penal.pdf"} dicts.
# `index`     — FAISS vector index.
#
# Critical rule: documents[i] always matches vector i in the FAISS index.
# This linkage is what maps "nearest vector" back to actual text.
# =============================================================================
documents: list[dict] = []
index = None


# =============================================================================
# SECTION 4: EMBEDDING
# -----------------------------------------------------------------------------
# Converts a text string into a float32 numpy vector using the local model.
# encode() returns a numpy array directly — no API call, no latency.
#
# normalize_embeddings=True puts all vectors on a unit sphere, which makes
# L2 distance equivalent to cosine similarity — better for semantic search.
# =============================================================================
def get_embedding(text: str) -> np.ndarray:
    vector = np.array(list(_embedder.embed([text]))[0])
    return vector.astype("float32")


# =============================================================================
# SECTION 5: FAISS INDEX
# -----------------------------------------------------------------------------
# IndexFlatL2 does exact nearest-neighbour search by L2 distance.
# With normalized vectors this is equivalent to cosine similarity search.
# "Flat" = no compression, full accuracy. Fine for 262 chunks (your PDF size).
# =============================================================================
def _init_index(dim: int) -> None:
    global index
    index = faiss.IndexFlatL2(dim)


# =============================================================================
# SECTION 6: SAVE & LOAD
# -----------------------------------------------------------------------------
# save_rag() — persist chunks + vectors to disk after ingestion.
#              Only called once (after first-time PDF ingestion).
#
# load_rag() — called at startup in agent.py.
#   Fast path : both files exist → load from disk in milliseconds.
#   Slow path : files missing   → read PDF, embed all chunks, save to disk.
#              With a local model, 262 chunks takes ~10-30 seconds on CPU.
#              After that, every subsequent startup is instant.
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
        print(f"[RAG] Ingestion complete. {len(documents)} chunks indexed.")


# =============================================================================
# SECTION 7: PDF READING
# -----------------------------------------------------------------------------
# Extracts all text from the PDF page by page and joins with newlines.
# pypdf handles standard text-layer PDFs well. If pages return empty strings
# your PDF is a scanned image — you'd need OCR (pytesseract) for that.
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
# SECTION 8: CHUNKING
# -----------------------------------------------------------------------------
# Sliding word-window over the full document text.
# step = CHUNK_SIZE - CHUNK_OVERLAP means each new window starts 320 words
# after the previous one, keeping 80 words of overlap.
# Chunks under 20 words (tail fragments) are skipped — not useful.
# =============================================================================
def _chunk_text(text: str, source: str) -> list[dict]:
    words = text.split()
    chunks = []
    step = CHUNK_SIZE - CHUNK_OVERLAP

    for i in range(0, len(words), step):
        window = words[i : i + CHUNK_SIZE]
        if len(window) < 20:
            continue
        chunks.append({"text": " ".join(window), "source": source})

    return chunks


# =============================================================================
# SECTION 9: INGESTION PIPELINE
# -----------------------------------------------------------------------------
# _add_chunks() embeds all chunks in one batched call (much faster than
# embedding one at a time). SentenceTransformer.encode() accepts a list
# and returns a 2D numpy array (n_chunks, dim) in one shot.
#
# We then add all vectors to FAISS at once with index.add(), and save.
# =============================================================================
def _add_chunks(chunks: list[dict]) -> None:
    global documents, index

    texts = [c["text"] for c in chunks]
    print(f"[RAG] Embedding {len(texts)} chunks in batch...")

    # Batch encode — fastembed streams via generator, collect into array
    embeddings = np.array(list(_embedder.embed(texts))).astype("float32")

    _init_index(embeddings.shape[1])  # dim = number of columns
    index.add(embeddings)
    documents.extend(chunks)

    save_rag()


def ingest_pdf(filepath: str) -> None:
    raw_text = _read_pdf(filepath)
    chunks   = _chunk_text(raw_text, source=filepath)
    _add_chunks(chunks)


# =============================================================================
# SECTION 10: RETRIEVAL
# -----------------------------------------------------------------------------
# At query time: embed the user's question with the same local model,
# search FAISS for the top_k nearest chunk vectors, map indices to text.
# Returns a formatted string injected into the LLM prompt by agent.py.
# =============================================================================
def retrieve(query: str, top_k: int = 5) -> str:
    if index is None or len(documents) == 0:
        return ""

    query_vector = get_embedding(query)
    distances, indices = index.search(
        np.array([query_vector]),   # shape (1, dim)
        top_k
    )

    results = []
    for i in indices[0]:
        if 0 <= i < len(documents):
            doc = documents[i]
            source_label = os.path.splitext(os.path.basename(doc['source']))[0]
            results.append(f"[Source: {source_label}]\n{doc['text']}")

    return "\n\n---\n\n".join(results)
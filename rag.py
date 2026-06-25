"""
rag.py — Malaysia Legal Documents RAG System
Structure-aware chunking (Act -> Part -> Section) + hybrid retrieval
(FAISS vector search + BM25 lexical search + citation-pattern exact lookup).
"""

import os
import re
import json
import glob
import numpy as np
import faiss
from pypdf import PdfReader
from fastembed import TextEmbedding
from rank_bm25 import BM25Okapi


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
SIMILARITY_THRESHOLD = 0.55  # L2 distance cutoff on the vector leg of hybrid search
DOCS_FILE            = "legal_docs.json"
INDEX_FILE           = "legal_index.faiss"
SOURCES_FILE         = "act_sources.json"   # optional, user-maintained: {"Act Name": "https://..."}
RRF_K                = 60    # standard reciprocal rank fusion constant
DOC_HEAD_CHARS       = 2500  # how much front-matter text to scan for per-doc metadata
MIN_CHUNK_WORDS      = 15    # chunks shorter than this are TOC noise/junk, discarded

# Structural markers tuned to actual "Laws of Malaysia" AGC reprint formatting
# (verified directly against the PDFs — these statutes do NOT write "Section N"
# in the body; the real format is a bare "N. " at the start of a line).
SECTION_BOUNDARY_RE = re.compile(r'^\s*(\d{1,3}[A-Z]?)\.\s', re.MULTILINE)

# ALL-CAPS "PART <roman>[letter]" — case-sensitive to avoid matching incidental
# lowercase "part" in running prose (confirmed false positive otherwise).
PART_RE = re.compile(r'^PART\s+([IVXLC]+[A-Z]?)\b', re.MULTILINE)

# Schedules restart their own numbering ("1. Shares of RM fully paid"), which
# collides with real section numbers — excluded from the index entirely.
SCHEDULE_RE = re.compile(
    r'^\s*(?:FIRST|SECOND|THIRD|FOURTH|FIFTH|SIXTH|SEVENTH|EIGHTH|NINTH|TENTH|'
    r'ELEVENTH|TWELFTH|THIRTEENTH|FOURTEENTH|FIFTEENTH)?\s*SCHEDULE\b',
    re.MULTILINE
)
# The front-matter table of contents also lists "FIRST SCHEDULE" / "SECOND
# SCHEDULE" etc as bare entries — confirmed these always sit within the first
# ~10% of the document, while real Schedule bodies sit in the final stretch.
# Skip matches inside that leading fraction so the TOC doesn't get mistaken
# for the real cutoff point.
SCHEDULE_TOC_GUARD_FRACTION = 0.10

DELETED_RE = re.compile(r'\[Deleted\]|\(Deleted|\(Omitted', re.IGNORECASE)

ACT_NUMBER_RE = re.compile(r'^\s*Act\s+(\d+)\s*$', re.IGNORECASE | re.MULTILINE)
# Allows the title to wrap onto a preceding ALL-CAPS line (confirmed needed —
# e.g. "EMPLOYEES SOCIAL\nSECURITY ACT 1969" is split across two lines).
ACT_TITLE_RE = re.compile(
    r'^((?:[A-Z][A-Z’\'\-,.() ]*\n)?[A-Z][A-Z’\'\-,.() ]*\bACT\s+\d{4})\s*$',
    re.MULTILINE
)
# Publisher boilerplate present in every reprint's front matter also matches
# the title pattern shape ("...UNDER THE AUTHORITY OF THE REVISION OF LAWS
# ACT 1968") — confirmed false positive, explicitly excluded.
ACT_TITLE_EXCLUDE = ("REVISION OF LAWS", "COMMISSIONER OF LAW")

AMENDMENT_DATE_PATTERNS = [
    re.compile(r'As at\s+(\d{1,2}\s+\w+\s+\d{4})', re.IGNORECASE),
    re.compile(r'Incorporating all amendments up to\s+(\d{1,2}\s+\w+\s+\d{4})', re.IGNORECASE),
    re.compile(r'came into operation on[\s.…]*(\d{1,2}\s+\w+\s+\d{4})', re.IGNORECASE | re.DOTALL),
]

# Query-side citation detection ("Section 4", "s. 4", "Seksyen 4" — the
# corpus itself is English-only, but a user may type a query in Malay).
CITATION_RE = re.compile(r'\b(?:section|s\.?|seksyen)\s*(\d{1,3}[A-Z]?)\b', re.IGNORECASE)


# =============================================================================
# SECTION 3: IN-MEMORY STORE
# =============================================================================
documents: list[dict] = []
index = None
bm25_index = None
known_acts: list[str] = []


def _load_act_sources() -> dict:
    if os.path.exists(SOURCES_FILE):
        with open(SOURCES_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


_ACT_SOURCES = _load_act_sources()


# =============================================================================
# SECTION 4: EMBEDDING
# =============================================================================
def get_embedding(text: str) -> np.ndarray:
    vector = np.array(list(_embedder.embed([text]))[0])
    return vector.astype("float32")


def _tokenize(text: str) -> list[str]:
    return re.findall(r'\w+', text.lower())


# =============================================================================
# SECTION 5: SAVE & LOAD
# =============================================================================
def save_rag() -> None:
    with open(DOCS_FILE, "w", encoding="utf-8") as f:
        json.dump(documents, f, indent=2, ensure_ascii=False)
    faiss.write_index(index, INDEX_FILE)
    print(f"[RAG] Saved {len(documents)} chunks to disk.")


def _build_bm25_index() -> None:
    """Rebuilt in-memory every load — cheap (pure tokenization, no ML call)
    and avoids keeping a second persisted file in sync with legal_docs.json."""
    global bm25_index, known_acts
    tokens = [_tokenize(d["text"]) for d in documents]
    bm25_index = BM25Okapi(tokens) if tokens else None
    known_acts = sorted({d["act"] for d in documents if d.get("act")}, key=len, reverse=True)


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
        pdfs = sorted(glob.glob(os.path.join(pdf_dir, "**", "*.pdf"), recursive=True))
        if not pdfs:
            raise FileNotFoundError(f"No PDF files found under '{pdf_dir}'.")

        print(f"[RAG] No saved index found. Ingesting {len(pdfs)} PDF(s)...")
        norm_root = os.path.normpath(pdf_dir)
        for pdf in pdfs:
            parent = os.path.normpath(os.path.dirname(pdf))
            category = "Uncategorized" if parent == norm_root else os.path.basename(parent)
            print(f"[RAG]   → [{category}] {os.path.basename(pdf)}")
            ingest_pdf(pdf, category)

        _build_and_save_index()
        print(f"[RAG] Ingestion complete. {len(documents)} chunks indexed.")

    _build_bm25_index()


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
    raw = "\n".join(pages)
    # Some reprints render PART headings with a stylized drop-cap "P" that
    # pypdf extracts onto its own line (confirmed in 3 of 15 PDFs, e.g.
    # "P\nART II" instead of "PART II") -- rejoin before structural parsing,
    # otherwise PART_RE silently misses the heading and every section after
    # it inherits the wrong (stale) current_part.
    return re.sub(r'P\n\s*ART(\s+[IVXLC]+[A-Z]?\b)', r'PART\1', raw)


# =============================================================================
# SECTION 7: PER-DOCUMENT METADATA (extracted once per PDF, from front matter)
# =============================================================================
def _extract_doc_metadata(raw_text: str, filepath: str) -> dict:
    head = raw_text[:DOC_HEAD_CHARS]

    act_number_match = ACT_NUMBER_RE.search(head)
    act_number = act_number_match.group(1) if act_number_match else None

    act = None
    for m in ACT_TITLE_RE.finditer(head):
        candidate = re.sub(r'\s+', ' ', m.group(1)).strip()
        if any(excluded in candidate for excluded in ACT_TITLE_EXCLUDE):
            continue
        act = candidate.title()
        break
    if act is None:
        act = os.path.splitext(os.path.basename(filepath))[0].replace("_", " ")

    amendment_date = None
    for pattern in AMENDMENT_DATE_PATTERNS:
        m = pattern.search(head)
        if m:
            amendment_date = m.group(1)
            break

    return {
        "act": act,
        "act_number": act_number,
        "amendment_date": amendment_date,
        "source_url": _ACT_SOURCES.get(act),
    }


# =============================================================================
# SECTION 8: STRUCTURAL CHUNKING (Act -> Part -> Section)
# -----------------------------------------------------------------------------
# Parses the document's actual structure instead of sliding a fixed-size
# window over raw text. Each Section is the natural chunk boundary; a section
# is only sub-split if it exceeds MAX_CHUNK_WORDS. Falls back to a sliding
# window only if no structural markers are found at all.
# =============================================================================
def _schedule_cutoff(text: str) -> int:
    """Real Schedule bodies sit in the final stretch of the document; the
    front-matter TOC also lists Schedule names but always within the first
    ~10%. Skip that leading fraction so the TOC isn't mistaken for the cutoff."""
    guard = SCHEDULE_TOC_GUARD_FRACTION * len(text)
    for m in SCHEDULE_RE.finditer(text):
        if m.start() > guard:
            return m.start()
    return len(text)


def _make_chunk(text: str, base: dict) -> dict:
    return {
        "text": text,
        "doc_type": "statute",
        "jurisdiction": "Malaysia",
        "language": "en",
        "in_force": not DELETED_RE.search(text),
        **base,
    }


def _split_long_span(span: str, base: dict) -> list[dict]:
    words = span.split()
    if len(words) < MIN_CHUNK_WORDS:
        return []
    if len(words) <= MAX_CHUNK_WORDS:
        return [_make_chunk(span, base)]

    step = MAX_CHUNK_WORDS - CHUNK_OVERLAP
    chunks = []
    for i in range(0, len(words), step):
        window = words[i: i + MAX_CHUNK_WORDS]
        if len(window) >= MIN_CHUNK_WORDS:
            chunks.append(_make_chunk(" ".join(window), base))
    return chunks


def _chunk_text(text: str, source: str, category: str, doc_meta: dict) -> list[dict]:
    text = text[:_schedule_cutoff(text)]

    events = sorted(
        [("part", m.start(), m.group(1)) for m in PART_RE.finditer(text)]
        + [("section", m.start(), m.group(1)) for m in SECTION_BOUNDARY_RE.finditer(text)],
        key=lambda e: e[1],
    )

    chunks = []
    current_part = None
    for idx, (kind, pos, value) in enumerate(events):
        end = events[idx + 1][1] if idx + 1 < len(events) else len(text)
        if kind == "part":
            current_part = value
            continue
        base = {
            "source": source,
            "category": category,
            "part": current_part,
            "section": value,
            **doc_meta,
        }
        chunks.extend(_split_long_span(text[pos:end].strip(), base))

    if not chunks:
        # No structural markers found at all (shouldn't happen for these 15
        # Acts, but kept as a safety net for any future PDF with a different
        # layout) — fall back to an unstructured sliding window.
        base = {"source": source, "category": category, "part": None, "section": None, **doc_meta}
        chunks = _split_long_span(text, base)

    return chunks


# =============================================================================
# SECTION 9: INGESTION PIPELINE
# =============================================================================
def ingest_pdf(filepath: str, category: str) -> None:
    raw_text = _read_pdf(filepath)
    doc_meta = _extract_doc_metadata(raw_text, filepath)
    chunks = _chunk_text(raw_text, source=filepath, category=category, doc_meta=doc_meta)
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
# SECTION 10: RETRIEVAL
# -----------------------------------------------------------------------------
# Two routes:
#   1. Citation route — query names an exact "Section N" of a known Act:
#      bypass embeddings entirely, return the exact chunk(s).
#   2. Hybrid route — conceptual queries: fuse FAISS (vector) + BM25 (lexical)
#      results via Reciprocal Rank Fusion.
# =============================================================================
def _resolve_act(query: str) -> str | None:
    q = query.lower()
    for act in known_acts:
        if act.lower() in q:
            return act
    return None


def _exact_citation_lookup(query: str) -> list[dict]:
    citation_match = CITATION_RE.search(query)
    if not citation_match:
        return []
    resolved_act = _resolve_act(query)
    if not resolved_act:
        return []
    section = citation_match.group(1)
    return [d for d in documents if d.get("act") == resolved_act and d.get("section") == section]


def _vector_candidates(query: str, pool_size: int) -> list[int]:
    query_vector = get_embedding(query)
    distances, indices = index.search(np.array([query_vector]), pool_size)
    return [
        int(i) for d, i in zip(distances[0], indices[0])
        if 0 <= i < len(documents) and d < SIMILARITY_THRESHOLD
    ]


def _bm25_candidates(query: str, pool_size: int) -> list[int]:
    if bm25_index is None:
        return []
    scores = bm25_index.get_scores(_tokenize(query))
    ranked = np.argsort(scores)[::-1][:pool_size]
    return [int(i) for i in ranked if scores[i] > 0]


def _hybrid_retrieve(query: str, top_k: int) -> list[dict]:
    pool = max(top_k * 3, 20)
    vector_rank = {doc_id: rank for rank, doc_id in enumerate(_vector_candidates(query, pool))}
    bm25_rank = {doc_id: rank for rank, doc_id in enumerate(_bm25_candidates(query, pool))}

    scored = []
    for doc_id in set(vector_rank) | set(bm25_rank):
        score = 0.0
        if doc_id in vector_rank:
            score += 1 / (RRF_K + vector_rank[doc_id])
        if doc_id in bm25_rank:
            score += 1 / (RRF_K + bm25_rank[doc_id])
        scored.append((score, doc_id))

    scored.sort(key=lambda x: x[0], reverse=True)
    return [documents[doc_id] for _, doc_id in scored[:top_k]]


def _format_chunk(doc: dict) -> str:
    act_label = doc.get("act") or "Unknown Act"
    act_number = f" (Act {doc['act_number']})" if doc.get("act_number") else ""
    part_label = doc.get("part") or "N/A"
    section_label = doc.get("section") or "N/A"
    in_force_label = doc.get("in_force", True)
    header = (
        f"[Act: {act_label}{act_number} | Part: {part_label} | "
        f"Section: {section_label} | In force: {in_force_label}]"
    )
    return f"{header}\n{doc['text']}"


def retrieve(query: str, top_k: int = 8) -> str:
    if index is None or len(documents) == 0:
        return ""

    # Exact citation lookup always uses the raw query — it matches literal
    # section numbers and act names, so expansion would only add noise.
    exact = _exact_citation_lookup(query)
    if exact:
        results = exact[:top_k]
    else:
        # Lazy import keeps rag.py usable standalone (e.g. re-indexing PDFs)
        # without requiring a live Groq key.
        from query_expansion import build_retrieval_query
        results = _hybrid_retrieve(build_retrieval_query(query), top_k)

    return "\n\n---\n\n".join(_format_chunk(d) for d in results)

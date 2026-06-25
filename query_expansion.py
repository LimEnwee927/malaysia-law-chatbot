"""
query_expansion.py — LLM-based query expansion for Malaysian legal terminology.

Bridges the gap between casual user language and statutory doctrinal terms
before vector/BM25 retrieval.

Swap expand_query() for a rules-based synonym dict at any time —
build_retrieval_query() and the rag.py wire-up are unchanged.
"""

import os
from openai import OpenAI

# =============================================================================
# FEATURE FLAG — set False to A/B test against the non-expanded baseline
# =============================================================================
USE_QUERY_EXPANSION = True

# Fast, cheap model — only doing terminology extraction, not legal reasoning
EXPANSION_MODEL = "llama-3.1-8b-instant"

# =============================================================================
# EXPANSION SYSTEM PROMPT
# =============================================================================
_SYSTEM_PROMPT = """\
You are a Malaysian legal terminology assistant.

Given a user's fact-pattern question, output ONLY a comma-separated list of \
relevant legal doctrines, concepts, and statutory terms that apply under \
Malaysian law. Rules:
- Output bare legal terms only — no section numbers, no act names, no \
  explanations, no full sentences.
- Constrain output to concepts relevant to Malaysian statutes, including: \
  Contracts Act 1950, Companies Act 2016, Evidence Act 1950, Penal Code, \
  Employment Act 1955, National Land Code 1965, Civil Law Act 1956.
- Output 5–10 terms maximum.

Examples:

User: Company B replies via email accepting the offer after Company A sent a letter.
Output: acceptance, postal rule, receipt rule, instantaneous communication, electronic acceptance, contract formation, offer and acceptance

User: A director approved a contract that benefits himself without telling the board.
Output: fiduciary duty, conflict of interest, self-dealing, duty to disclose, director duties, breach of duty, corporate governance

User: My employer fired me without any notice or reason.
Output: termination of employment, wrongful dismissal, notice period, just cause and excuse, constructive dismissal, domestic inquiry

User: The accused claimed he was insane at the time of the offence.
Output: unsound mind, criminal responsibility, insanity defence, McNaghten rules, mental disorder, voluntary act
"""

# =============================================================================
# CLIENT (lazy-initialised so import doesn't fail if key is absent at module load)
# =============================================================================
_client: OpenAI | None = None


def _get_client() -> OpenAI | None:
    global _client
    if _client is not None:
        return _client
    try:
        from config import GROQ_API_KEY
    except (ImportError, RuntimeError):
        GROQ_API_KEY = os.environ.get("GROQ_API_KEY")
    if not GROQ_API_KEY:
        return None
    _client = OpenAI(api_key=GROQ_API_KEY, base_url="https://api.groq.com/openai/v1")
    return _client


# =============================================================================
# PUBLIC API
# =============================================================================
def expand_query(user_query: str) -> str:
    """Return a comma-separated string of Malaysian legal terms for the query.

    Returns an empty string on any error so retrieval always continues.
    Swap this function's body for a rules-based lookup without touching anything else.
    """
    client = _get_client()
    if client is None:
        print("[QueryExpansion] Warning: no GROQ_API_KEY — skipping expansion.")
        return ""
    try:
        response = client.chat.completions.create(
            model=EXPANSION_MODEL,
            messages=[
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": user_query},
            ],
            temperature=0.0,
            max_tokens=120,
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        print(f"[QueryExpansion] Warning: expansion failed ({e}), using raw query.")
        return ""


def build_retrieval_query(user_query: str) -> str:
    """Append LLM-expanded legal terms to the original query.

    The original query is always preserved — legal terms are appended so
    both FAISS semantic search and BM25 keyword matching benefit from the
    richer vocabulary without losing the user's exact phrasing.

    Returns user_query unchanged when USE_QUERY_EXPANSION is False or
    expansion produces no output.
    """
    if not USE_QUERY_EXPANSION:
        return user_query
    terms = expand_query(user_query)
    if not terms:
        return user_query
    return f"{user_query} {terms}"

"""
eval_query_expansion.py — A/B hit-rate comparison for query expansion.

Fill TEST_CASES with real Malaysian law fact patterns and the expected
terms/phrases that should appear somewhere in the top-k retrieved chunks
(act name fragment, section number, key doctrine phrase, etc.).

Run: python eval_query_expansion.py
"""

import sys
import os

sys.path.insert(0, os.path.dirname(__file__))

import query_expansion as qe
from rag import load_rag, retrieve

# =============================================================================
# TEST CASES
# "query"    — casual user question (what Juri actually receives)
# "expected" — list of strings that should appear in the retrieved chunk text
#              or metadata. Partial matches count (case-insensitive substring).
#              Use key doctrines, section numbers, or short phrase fragments.
# =============================================================================
TEST_CASES = [
    {
        "query": "Company B replies via email accepting the offer",
        "expected": ["acceptance", "receipt rule"],   # fill with real expected sections/terms
    },
    {
        "query": "A director approved a deal that personally benefited him without board approval",
        "expected": ["fiduciary", "conflict of interest"],
    },
    {
        "query": "My employer terminated me without giving any notice",
        "expected": ["termination", "notice"],
    },
    {
        "query": "The accused says he did not know what he was doing because he was mentally ill",
        "expected": ["unsound mind", "criminal responsibility"],
    },
]

TOP_K = 8


def _hit_rate(results_text: str, expected: list[str]) -> float:
    """Fraction of expected terms that appear (case-insensitive) in results."""
    if not expected:
        return 0.0
    lower = results_text.lower()
    hits = sum(1 for term in expected if term.lower() in lower)
    return hits / len(expected)


def _retrieve_with_flag(query: str, expansion_on: bool) -> str:
    """Call retrieve() with expansion toggled via the module-level flag."""
    qe.USE_QUERY_EXPANSION = expansion_on
    return retrieve(query, TOP_K)


def run_eval() -> None:
    print("Loading RAG index...")
    load_rag("legal_documents")
    print(f"\nEvaluating {len(TEST_CASES)} test cases  |  top_k={TOP_K}\n")

    col_q   = 52
    col_wo  = 10
    col_w   = 8
    header  = f"{'Query':<{col_q}} {'No expansion':>{col_wo}} {'Expanded':>{col_w}}  Expanded terms added"
    print(header)
    print("-" * 120)

    total_without = 0.0
    total_with    = 0.0

    for tc in TEST_CASES:
        query    = tc["query"]
        expected = tc["expected"]

        # Run both legs; flag is reset to True after eval
        score_without = _hit_rate(_retrieve_with_flag(query, expansion_on=False), expected)
        expanded_query = qe.build_retrieval_query(query)          # capture what was added
        score_with    = _hit_rate(_retrieve_with_flag(query, expansion_on=True),  expected)

        total_without += score_without
        total_with    += score_with

        added_terms = expanded_query[len(query):].strip()
        q_display   = (query[:col_q - 3] + "...") if len(query) > col_q else query
        terms_display = (added_terms[:54] + "...") if len(added_terms) > 57 else added_terms

        print(f"{q_display:<{col_q}} {score_without:>{col_wo}.0%} {score_with:>{col_w}.0%}  {terms_display}")

    n = len(TEST_CASES)
    print("-" * 120)
    print(f"{'OVERALL HIT RATE':<{col_q}} {total_without/n:>{col_wo}.0%} {total_with/n:>{col_w}.0%}")

    # Restore default state
    qe.USE_QUERY_EXPANSION = True


if __name__ == "__main__":
    run_eval()

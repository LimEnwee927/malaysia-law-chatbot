 
import os
import json
import requests
 
 
# =============================================================================
# SECTION 1: SERPAPI KEY
# -----------------------------------------------------------------------------
# Reads from config.py first, falls back to environment variable.
# Get your key at: https://serpapi.com/
# =============================================================================
try:
    from config import SERPAPI_KEY
except ImportError:
    SERPAPI_KEY = os.environ.get("SERPAPI_KEY")
 
 
# =============================================================================
# SECTION 2: TOOL DEFINITIONS (sent to the LLM)
# -----------------------------------------------------------------------------
# This list tells the LLM what tools exist and how to call them.
# The LLM reads the "description" and "parameters" fields to decide when and
# how to use a tool — so descriptions should be clear and specific.
#
# When the LLM wants to search, it returns a tool_call with:
#   name      = "search_web"
#   arguments = {"query": "whatever it wants to search for"}
#
# agent.py picks that up, calls execute_tool(), which calls search_web() here.
# =============================================================================
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_web",
            "description": (
                "Search the web for current information about Malaysian law, "
                "recent court cases, legal news, or any topic not covered by "
                "the Penal Code knowledge base. Use this when the user asks "
                "about recent events, specific case outcomes, or anything "
                "that may have changed after the PDF was written."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": (
                            "The search query. Be specific — include 'Malaysia' "
                            "and relevant legal terms for best results. "
                            "Example: 'Malaysia Penal Code 302 murder sentence 2024'"
                        )
                    }
                },
                "required": ["query"]
            }
        }
    }
]
 
 
# =============================================================================
# SECTION 3: SEARCH FUNCTION
# -----------------------------------------------------------------------------
# Calls the SerpAPI Google Search endpoint and returns a clean text summary
# the LLM can read directly.
#
# We request up to 5 organic results and format each as:
#   [1] Title
#       URL
#       Snippet
#
# Why format as plain text? The LLM receives tool results as a single string
# (the "tool" role message in agent.py). Structured plain text is easier for
# the model to parse than raw JSON.
#
# MAX_RESULTS = 5 is a good balance — enough context without flooding the
# model's context window with too many snippets.
# =============================================================================
SERPAPI_URL = "https://serpapi.com/search"
MAX_RESULTS = 5
 
 
def search_web(query: str) -> str:
    """
    Search Google via SerpAPI and return a formatted string of results.
    Returns an error message string (not an exception) so the LLM can
    reason about the failure gracefully.
    """
    if not SERPAPI_KEY:
        return (
            "[Search Error] SERPAPI_KEY is not set. "
            "Add it to config.py or set the SERPAPI_KEY environment variable."
        )
 
    try:
        params = {
            "q":       query,
            "api_key": SERPAPI_KEY,
            "engine":  "google",
            "num":     MAX_RESULTS,
            "hl":      "en",       # language: English
            "gl":      "my",       # country: Malaysia (improves local results)
        }
 
        response = requests.get(SERPAPI_URL, params=params, timeout=10)
        response.raise_for_status()
        data = response.json()
 
        # Extract organic results
        results = data.get("organic_results", [])
 
        if not results:
            return f"[Search] No results found for: '{query}'"
 
        # Format results as readable text for the LLM
        lines = [f"Search results for: '{query}'\n"]
        for i, result in enumerate(results[:MAX_RESULTS], 1):
            title   = result.get("title",   "No title")
            link    = result.get("link",    "No URL")
            snippet = result.get("snippet", "No description available.")
            lines.append(f"[{i}] {title}\n    {link}\n    {snippet}\n")
 
        return "\n".join(lines)
 
    except requests.exceptions.Timeout:
        return "[Search Error] Request timed out. Try again."
 
    except requests.exceptions.HTTPError as e:
        return f"[Search Error] HTTP error: {e}"
 
    except Exception as e:
        return f"[Search Error] Unexpected error: {str(e)}"
 
import os

GROQ_API_KEY = os.environ.get("GROQ_API_KEY")
SERPAPI_KEY  = os.environ.get("SERPAPI_KEY")

if not GROQ_API_KEY:
    raise RuntimeError("GROQ_API_KEY environment variable is not set.")

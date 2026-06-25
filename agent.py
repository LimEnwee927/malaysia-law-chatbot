"""
agent.py — Malaysia Law Chatbot Agent
Combines: RAG (Penal Code) + Tool Use (web search) + Short-Term Memory
"""

import json
import os
from openai import OpenAI
from prompts import SYSTEM_PROMPT
from tools import TOOLS, search_web
from rag import load_rag, retrieve


# =============================================================================
# SECTION 1: API CLIENT
# =============================================================================
try:
    from config import GROQ_API_KEY
except ImportError:
    GROQ_API_KEY = os.environ.get("GROQ_API_KEY")

client = OpenAI(
    api_key=GROQ_API_KEY,
    base_url="https://api.groq.com/openai/v1"
)

MODEL = "llama-3.3-70b-versatile"


# =============================================================================
# SECTION 2: LOAD RAG KNOWLEDGE BASE
# =============================================================================
load_rag("legal_documents")


# =============================================================================
# SECTION 4: TOOL SAFETY
# =============================================================================
ALLOWED_TOOLS = {"search_web"}


def execute_tool(tool_name: str, tool_args: dict) -> str:
    if tool_name not in ALLOWED_TOOLS:
        return f"[Tool Error] '{tool_name}' is not an allowed tool."
    try:
        if tool_name == "search_web":
            query = tool_args.get("query", "")
            if not query:
                return "[Tool Error] search_web requires a 'query' argument."
            return search_web(query)
    except Exception as e:
        return f"[Tool Error] {tool_name} failed: {str(e)}"
    return "[Tool Error] Tool executed but returned no result."


# =============================================================================
# SECTION 5: AGENT
# =============================================================================
class LawAgent:

    def __init__(self):
        self.conversation_history: list[dict] = []

    def _build_user_message(self, user_request: str) -> str:
        """Retrieve RAG context and prepend it to the user's question."""
        rag_context = retrieve(user_request, top_k=8)
        if rag_context:
            return (
                "### Retrieved Legal Context\n"
                "(Answer using ONLY the excerpts below. Do not use outside knowledge.)\n\n"
                f"{rag_context}\n\n"
                "---\n\n"
                f"### User Question:\n{user_request}"
            )
        return user_request

    def _run_tool_loop(self, messages: list[dict]) -> str:
        """Call the LLM, handle any tool calls, return the final text reply."""
        MAX_TOOL_TURNS = 5

        for _ in range(MAX_TOOL_TURNS):
            response = client.chat.completions.create(
                model=MODEL,
                messages=messages,
                tools=TOOLS,
                tool_choice="auto",
                temperature=0.3,
                max_tokens=2048,
            )

            message = response.choices[0].message

            if not message.tool_calls:
                return message.content or ""

            # Append assistant tool-call request
            messages.append({
                "role": "assistant",
                "content": message.content,
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.function.name,
                            "arguments": tc.function.arguments,
                        }
                    }
                    for tc in message.tool_calls
                ]
            })

            # Execute tools and append results
            for tc in message.tool_calls:
                tool_args = json.loads(tc.function.arguments)
                result    = execute_tool(tc.function.name, tool_args)
                messages.append({
                    "role":         "tool",
                    "tool_call_id": tc.id,
                    "content":      result,
                })

        return "[Agent] Could not produce a final answer after tool use."

    def generate_answer(self, user_request: str) -> str:
        # 1. Inject RAG context into the user message
        augmented_message = self._build_user_message(user_request)

        # 2. Add to short-term memory
        self.conversation_history.append({"role": "user", "content": augmented_message})

        # 3. Build full message list
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            *self.conversation_history,
        ]

        # 4. Call LLM (with tool loop)
        reply = self._run_tool_loop(messages)

        # 5. Store reply in short-term memory
        self.conversation_history.append({"role": "assistant", "content": reply})

        return reply

    def reset_conversation(self) -> None:
        self.conversation_history = []
        print("[Agent] Conversation cleared.")
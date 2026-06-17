"""
app.py — Run the Malaysia Law Chatbot
Usage:  python app.py
"""
 
import sys
from rag import load_rag
from agent import LawAgent
 
BANNER = """
╔══════════════════════════════════════════════════════╗
║        Malaysia Penal Code Legal Assistant           ║
║  Powered by Groq LLM  +  RAG (Penal Code PDF)       ║
╚══════════════════════════════════════════════════════╝
Type your legal question and press Enter.
Commands:
  /reset   — clear conversation history
  /quit    — exit
"""
 
 
def main():
    # ── 1. Load RAG knowledge base ────────────────────────────────────────────
    try:
        load_rag("penal.pdf")          # ← put your PDF here
    except FileNotFoundError:
        print("[ERROR] penal.pdf not found in the current directory.")
        print("        Place the Malaysia Penal Code PDF as 'penal.pdf' and retry.")
        sys.exit(1)
    except Exception as e:
        print(f"[ERROR] Failed to load PDF: {e}")
        sys.exit(1)
 
    # ── 2. Start agent ────────────────────────────────────────────────────────
    agent = LawAgent()
    print(BANNER)
 
    # ── 3. Chat loop ──────────────────────────────────────────────────────────
    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n[Bye!]")
            break
 
        if not user_input:
            continue
 
        if user_input.lower() == "/quit":
            print("[Bye!]")
            break
 
        if user_input.lower() == "/reset":
            agent.reset_conversation()
            print("[System] Conversation reset.")
            continue
 
        # ── Get answer ────────────────────────────────────────────────────────
        try:
            print("\nAssistant: ", end="", flush=True)
            answer = agent.generate_answer(user_input)
            print(answer)
            print()
        except Exception as e:
            print(f"\n[ERROR] {e}\n")
 
 
if __name__ == "__main__":
    main()
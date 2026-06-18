"""
api.py — FastAPI backend + frontend for Malaysia Law Chatbot
Run: uvicorn api:app --reload
"""

import uuid
import os
import time
from typing import Optional

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel

from agent import LawAgent


# =========================
# APP SETUP
# =========================

app = FastAPI(title="Malaysia Law Chatbot API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

SESSION_TTL = 1800  # seconds — sessions idle for 30 min are deleted

# Each entry: { "agent": LawAgent, "last_used": float (unix timestamp) }
sessions: dict[str, dict] = {}


# =========================
# SESSION MANAGEMENT
# =========================

def _purge_expired_sessions() -> None:
    now = time.time()
    expired = [sid for sid, s in sessions.items()
               if now - s["last_used"] > SESSION_TTL]
    for sid in expired:
        del sessions[sid]


def get_or_create_session(session_id: Optional[str]) -> tuple[str, LawAgent]:
    _purge_expired_sessions()
    now = time.time()

    if session_id and session_id in sessions:
        sessions[session_id]["last_used"] = now
        return session_id, sessions[session_id]["agent"]

    new_id = str(uuid.uuid4())
    sessions[new_id] = {"agent": LawAgent(), "last_used": now}
    return new_id, sessions[new_id]["agent"]


# =========================
# FRONTEND SETUP
# =========================

FRONTEND_DIR = "frontend"

app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")


@app.get("/")
def home():
    return FileResponse(os.path.join(FRONTEND_DIR, "index.html"))


@app.get("/health")
def health():
    return {"status": "ok", "active_sessions": len(sessions)}


# =========================
# REQUEST MODELS
# =========================

class ChatRequest(BaseModel):
    message: str
    session_id: Optional[str] = None


class ResetRequest(BaseModel):
    session_id: Optional[str] = None


# =========================
# API ROUTES
# =========================

@app.post("/chat")
async def chat(req: ChatRequest):
    try:
        session_id, agent = get_or_create_session(req.session_id)
        reply = agent.generate_answer(req.message)
        return {"reply": reply, "session_id": session_id}
    except Exception as e:
        return {"error": str(e)}


@app.post("/reset")
def reset(req: ResetRequest):
    if req.session_id and req.session_id in sessions:
        sessions[req.session_id]["agent"].reset_conversation()
        sessions[req.session_id]["last_used"] = time.time()
        return {"status": "conversation reset", "session_id": req.session_id}
    return {"status": "session not found"}

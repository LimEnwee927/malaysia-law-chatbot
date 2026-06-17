"""
api.py — FastAPI backend + frontend for Malaysia Law Chatbot
Run: uvicorn api:app --reload
"""

import uuid
import os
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

sessions: dict[str, LawAgent] = {}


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
    return {"status": "ok"}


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
        session_id = req.session_id
        if not session_id or session_id not in sessions:
            session_id = str(uuid.uuid4())
            sessions[session_id] = LawAgent()
        reply = sessions[session_id].generate_answer(req.message)
        return {"reply": reply, "session_id": session_id}
    except Exception as e:
        return {"error": str(e)}


@app.post("/reset")
def reset(req: ResetRequest):
    if req.session_id and req.session_id in sessions:
        sessions[req.session_id].reset_conversation()
        return {"status": "conversation reset", "session_id": req.session_id}
    return {"status": "session not found"}

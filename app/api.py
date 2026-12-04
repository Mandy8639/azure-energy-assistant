"""FastAPI surface (async handlers; the pipeline runs in a worker thread)."""
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from .assistant import EnergyAssistant

app = FastAPI(title="Azure Energy Assistant (local emulation)")

# The React frontend (frontend/) is served from a different origin than this
# API — the Vite dev server locally, GitHub Pages for the built demo — so it
# needs CORS to call /ask, /health and /audit when a live API is reachable.
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "https://mandy8639.github.io",
    ],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

assistant = EnergyAssistant()


class AskRequest(BaseModel):
    question: str


@app.get("/health")
async def health():
    return {"status": "ok", "documents": len(assistant.index.docs),
            "chunks": len(assistant.index.chunks)}


@app.post("/ask")
async def ask(req: AskRequest):
    return await assistant.ask_async(req.question)


@app.get("/audit")
async def audit():
    return {"records": assistant.audit.records}

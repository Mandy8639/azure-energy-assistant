"""FastAPI surface (async handlers; the pipeline runs in a worker thread)."""
from fastapi import FastAPI
from pydantic import BaseModel

from .assistant import EnergyAssistant

app = FastAPI(title="Azure Energy Assistant (local emulation)")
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

"""FastAPI wrapper exposing the research agent as a streaming HTTP API.

Run locally:  uvicorn server:app --reload --port 8000
In prod (Railway):  uvicorn server:app --host 0.0.0.0 --port $PORT
"""

from __future__ import annotations

import json
import logging
import os

from dotenv import load_dotenv

load_dotenv()

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from agent import MODEL, ResearchAgent

logger = logging.getLogger("uvicorn.error")

app = FastAPI(title="Robotics Research Agent", version="1.0.0")

_origins = [o.strip() for o in os.getenv("ALLOWED_ORIGINS", "*").split(",") if o.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_origins,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

agent = ResearchAgent()


class ChatMessage(BaseModel):
    role: str = Field(pattern="^(user|assistant)$")
    content: str = Field(min_length=1, max_length=32_000)


class ChatRequest(BaseModel):
    messages: list[ChatMessage] = Field(min_length=1, max_length=60)


@app.get("/")
def root() -> dict:
    return {"service": "robotics-research-agent", "model": MODEL, "chat": "POST /api/chat"}


@app.get("/healthz")
def healthz() -> dict:
    return {"status": "ok"}


@app.post("/api/chat")
async def chat(req: ChatRequest) -> StreamingResponse:
    if req.messages[-1].role != "user":
        raise HTTPException(status_code=400, detail="Last message must be from the user.")

    async def event_stream():
        try:
            async for event in agent.run([m.model_dump() for m in req.messages]):
                yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
        except Exception:
            logger.exception("agent run failed")
            payload = {"type": "error", "message": "The agent hit an unexpected error. Please retry."}
            yield f"data: {json.dumps(payload)}\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )

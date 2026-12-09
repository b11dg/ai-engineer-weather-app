"""Chat API (module 14): FastAPI + in-memory history + OpenRouter LLM.

Endpoints:
    POST /chat              send a message, get an LLM reply, keep the history
    GET  /history/{user_id} return the stored conversation for one user

Both endpoints require the X-API-Key header. The key is read from the
API_KEY environment variable (a demo default is used if it is not set).

Usage:
    uvicorn api_server:app --reload
or, from the repo root:
    uvicorn module_14.api_server:app --reload

API:    OpenRouter via langchain-openai (key in ../.env as MODEL_API_KEY)
"""

from __future__ import annotations

import os
import secrets
from pathlib import Path

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException, Security, status
from fastapi.security import APIKeyHeader
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

MODEL_API_KEY = os.getenv("MODEL_API_KEY")
BASE_URL = "https://openrouter.ai/api/v1"
MODEL = "nvidia/nemotron-3.5-super-vl:free"

# Client-facing key for this API, not the OpenRouter key.
API_KEY = os.getenv("API_KEY", "secret-api-key")
API_KEY_HEADER = "X-API-Key"

SYSTEM_PROMPT = (
    "Ти — дружній AI-асистент. Відповідай українською мовою, коротко і по суті."
)

if not MODEL_API_KEY:
    raise RuntimeError(
        "MODEL_API_KEY is not set. Put it in the .env file in the repo root."
    )

app = FastAPI(
    title="Chat API",
    description="Chat with an LLM and keep per-user history in memory.",
    version="1.0.0",
)

# user_id -> [{"role": "user" | "assistant", "content": "..."}]
fake_db: dict[str, list[dict[str, str]]] = {}

model = ChatOpenAI(
    model=MODEL,
    api_key=MODEL_API_KEY,
    base_url=BASE_URL,
    temperature=0.7,
)

api_key_header = APIKeyHeader(name=API_KEY_HEADER, auto_error=False)


def verify_api_key(api_key: str | None = Security(api_key_header)) -> None:
    """Reject requests without a valid X-API-Key header."""
    if not api_key or not secrets.compare_digest(api_key, API_KEY):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing API key",
            headers={"WWW-Authenticate": API_KEY_HEADER},
        )


class ChatRequest(BaseModel):
    user_id: str = Field(..., examples=["123"])
    message: str = Field(..., examples=["Привіт, як справи?"])


class ChatResponse(BaseModel):
    response: str


class HistoryMessage(BaseModel):
    role: str
    content: str


class HistoryResponse(BaseModel):
    user_id: str
    history: list[HistoryMessage]


def message_text(message: AIMessage) -> str:
    """Return plain text for an AI message whose content may be blocks."""
    if isinstance(message.content, str):
        return message.content.strip()

    parts: list[str] = []
    for block in message.content:
        if isinstance(block, str):
            parts.append(block)
        elif isinstance(block, dict) and block.get("type") == "text":
            parts.append(block.get("text", ""))
    return "".join(parts).strip()


def to_langchain_messages(history: list[dict[str, str]]) -> list:
    messages: list = [SystemMessage(content=SYSTEM_PROMPT)]
    for item in history:
        if item["role"] == "assistant":
            messages.append(AIMessage(content=item["content"]))
        else:
            messages.append(HumanMessage(content=item["content"]))
    return messages


@app.post(
    "/chat",
    response_model=ChatResponse,
    dependencies=[Depends(verify_api_key)],
    summary="Send a message and get an LLM reply",
)
def chat(request: ChatRequest) -> ChatResponse:
    history = fake_db.get(request.user_id, [])

    messages = to_langchain_messages(history)
    messages.append(HumanMessage(content=request.message))

    try:
        answer = message_text(model.invoke(messages))
    except Exception as error:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"LLM request failed: {error}",
        ) from error

    if not answer:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="LLM returned an empty response",
        )

    fake_db.setdefault(request.user_id, []).extend(
        [
            {"role": "user", "content": request.message},
            {"role": "assistant", "content": answer},
        ]
    )

    return ChatResponse(response=answer)


@app.get(
    "/history/{user_id}",
    response_model=HistoryResponse,
    dependencies=[Depends(verify_api_key)],
    summary="Get the full conversation for one user",
    responses={404: {"description": "User not found"}},
)
def history(user_id: str) -> HistoryResponse:
    if user_id not in fake_db:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No history for user {user_id}",
        )

    return HistoryResponse(
        user_id=user_id,
        history=[HistoryMessage(**item) for item in fake_db[user_id]],
    )

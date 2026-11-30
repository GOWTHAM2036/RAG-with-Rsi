"""Offline regression tests for the Conversational Intent Router and chat modes."""

import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any
from unittest.mock import patch

import httpx
import pytest
from evorag.config import Embeddings, RagSettings, Settings, Storage
from evorag.intent_router import classify_intent
from evorag.main import create_app

pytestmark = pytest.mark.anyio
API = "/api/v1"


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


def _mock_transport(
    settings: Settings,
    request: httpx.Request,
    *,
    ollama_down: bool = False,
    calls: dict[str, int] | None = None,
) -> httpx.Response:
    path = request.url.path
    if calls is not None:
        calls[path] = calls.get(path, 0) + 1
    if ollama_down:
        raise httpx.ConnectError("ollama_down", request=request)
    gen = settings.runtime.generation_model
    emb = settings.runtime.embedding_model
    if path == "/api/tags":
        return httpx.Response(
            200,
            json={"models": [{"name": m, "digest": f"d-{m}", "size": 16} for m in (gen, emb)]},
        )
    if path == "/api/ps":
        return httpx.Response(200, json={"models": []})
    body = json.loads(request.content)
    if path == "/api/show":
        caps = ["completion"] if body["model"] == gen else ["embedding"]
        return httpx.Response(200, json={"capabilities": caps})
    if path == "/api/embed":
        return httpx.Response(
            200, json={"model": emb, "embeddings": [[1.0, 0.0] for _ in body["input"]]}
        )
    assert path == "/api/chat"
    sys_msg = body["messages"][0]["content"]
    if "general conversation mode" in sys_msg:
        content = "General knowledge answer: 2 + 2 equals 4."
    else:
        payload: dict[str, Any] = {
            "status": "answered",
            "answer": "EvoRag uses SQLite WAL and custom BM25.",
            "claims": [
                {
                    "text": "EvoRag uses SQLite WAL and custom BM25.",
                    "evidence_ids": ["E1"],
                }
            ],
            "limitations": [],
        }
        content = json.dumps(payload)
    return httpx.Response(
        200,
        json={
            "model": gen,
            "message": {"role": "assistant", "content": content},
            "done": True,
            "done_reason": "stop",
        },
    )


@asynccontextmanager
async def _client(
    directory: Path,
    *,
    ram_bytes: int = 32 * 1024**3,
    ollama_down: bool = False,
    allow_general: bool = True,
    calls: dict[str, int] | None = None,
) -> AsyncIterator[tuple[httpx.AsyncClient, Any]]:
    settings = Settings(
        storage=Storage(database_path=directory / "meta.sqlite3"),
        embeddings=Embeddings(dimensions=2),
        rag=RagSettings(enabled=True, allow_general_conversation=allow_general),
    )
    app = create_app(
        settings,
        transport=httpx.MockTransport(
            lambda r: _mock_transport(settings, r, ollama_down=ollama_down, calls=calls)
        ),
    )
    async with app.router.lifespan_context(app):
        with (
            patch.object(app.state.ingestion.resources, "_ram_probe", return_value=ram_bytes),
            patch.object(app.state.inference.coordinator, "ram_probe", return_value=ram_bytes),
        ):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://test"
            ) as client:
                yield client, app


def test_deterministic_intent_classification() -> None:
    assert classify_intent("Hi").intent == "GREETING"
    assert classify_intent("Hello").intent == "GREETING"
    assert classify_intent("Hey").intent == "GREETING"
    assert classify_intent("Good morning").intent == "GREETING"
    assert classify_intent("Thank you").intent == "GRATITUDE"
    assert classify_intent("Bye").intent == "FAREWELL"
    assert classify_intent("Who are you?").intent == "IDENTITY"
    assert classify_intent("What can you do?").intent == "HELP"

    # Substantive query starting with greeting must NOT be classified as GREETING.
    hi_rag = classify_intent("Hi, explain SQLite WAL from my documents.")
    assert hi_rag.intent == "KNOWLEDGE_QUERY"
    assert hi_rag.route == "knowledge_rag"

    assert classify_intent("Summarize my document.").intent == "DOCUMENT_SUMMARIZATION"
    assert classify_intent("Compare dense and sparse retrieval.").intent == "DOCUMENT_COMPARISON"
    assert classify_intent("What did you mean by that?", has_history=True).intent == (
        "CONVERSATIONAL_FOLLOWUP"
    )
    assert classify_intent("Explain the previous answer.", has_history=True).intent == (
        "CONVERSATIONAL_FOLLOWUP"
    )
    assert classify_intent("What documents are available?").intent == "DOCUMENT_INVENTORY"
    assert classify_intent("List my documents.").intent == "DOCUMENT_INVENTORY"
    assert classify_intent("How many chunks are stored?").intent == "DOCUMENT_INVENTORY"
    assert classify_intent("Which models are installed?").intent == "MODEL_STATUS"
    assert classify_intent("How much RAM is available?").intent == "SYSTEM_RESOURCES"
    assert classify_intent("What is the current RSI configuration?").intent == "RSI_STATUS"
    assert classify_intent("Explain SQLite WAL.").intent == "KNOWLEDGE_QUERY"


async def test_greetings_bypass_retrieval_and_work_without_ollama_or_ram(tmp_path: Path) -> None:
    calls: dict[str, int] = {}
    async with _client(tmp_path, ram_bytes=1 * 1024**3, ollama_down=True, calls=calls) as (
        client,
        _,
    ):
        for msg, expected_substr in [
            ("Hi", "Hello! How can I help you today?"),
            ("Hello", "Hello! How can I help you today?"),
            ("Hey", "Hello! How can I help you today?"),
            ("Good morning", "Hello! How can I help you today?"),
            ("Thank you", "You're welcome"),
            ("Bye", "Goodbye"),
            ("Who are you?", "EvoRAG"),
        ]:
            resp = await client.post(
                API + "/rag/query",
                json={"question": msg, "conversation_id": "conv-greet"},
            )
            assert resp.status_code == 200, resp.text
            data = resp.json()
            assert expected_substr in data["answer"]
            assert data["citations"] == []
            assert data["response_route"] == "direct_conversational"
            assert data["grounding_type"] == "conversational"
            assert "SQLite" not in data["answer"]

        # Verify NDJSON streaming works for simple greetings with no retrieval/LLM calls.
        stream_resp = await client.post(
            API + "/rag/query/stream",
            json={"question": "Hi", "conversation_id": "conv-stream"},
        )
        assert stream_resp.status_code == 200
        frames = [json.loads(line) for line in stream_resp.text.strip().splitlines()]
        assert frames[-1]["event"] == "completed"
        assert frames[-1]["response"]["grounding_type"] == "conversational"
        assert frames[-1]["response"]["citations"] == []
        assert calls == {}


async def test_knowledge_query_general_chat_and_followup_isolation(tmp_path: Path) -> None:
    async with _client(tmp_path) as (client, _):
        doc = await client.post(
            API + "/documents",
            headers={"X-Filename": "wal.md"},
            content=b"EvoRag uses SQLite WAL and custom BM25.",
        )
        assert doc.status_code == 201
        doc_id = doc.json()["document_id"]
        emb = await client.post(f"{API}/documents/{doc_id}/embed?version=1")
        assert emb.status_code == 200

        # Greeting-prefixed knowledge query uses Route C (knowledge_rag).
        rag_resp = await client.post(
            API + "/rag/query",
            json={
                "question": "Hi, explain SQLite WAL from my documents.",
                "conversation_id": "conv-a",
            },
        )
        assert rag_resp.status_code == 200
        rag_data = rag_resp.json()
        assert rag_data["response_route"] == "knowledge_rag"
        assert rag_data["grounding_type"] == "document_grounded"
        assert len(rag_data["citations"]) >= 1

        # Follow-up in conv-a resolves via history; conv-b has no history and abstains honestly.
        followup_a = await client.post(
            API + "/rag/query",
            json={"question": "What did you mean by that?", "conversation_id": "conv-a"},
        )
        assert followup_a.status_code == 200
        assert followup_a.json()["response_route"] == "conversation_followup"

        followup_b = await client.post(
            API + "/rag/query",
            json={"question": "Explain the previous answer.", "conversation_id": "conv-b"},
        )
        assert followup_b.status_code == 200
        assert followup_b.json()["admission_outcome"] == "insufficient_evidence"
        assert followup_b.json()["citations"] == []

        # General chat mode executes Route B without fabricated citations.
        gen_resp = await client.post(
            API + "/rag/query",
            json={"question": "What is 2 + 2?", "chat_mode": "general_chat"},
        )
        assert gen_resp.status_code == 200
        gen_data = gen_resp.json()
        assert gen_data["response_route"] == "general_conversation"
        assert gen_data["grounding_type"] == "general_knowledge"
        assert gen_data["citations"] == []


async def test_resource_rejection_and_disabled_general_conversation(tmp_path: Path) -> None:
    async with _client(tmp_path, ram_bytes=1 * 1024**3, allow_general=True) as (client, _):
        rejected = await client.post(
            API + "/rag/query",
            json={"question": "What is 2 + 2?", "chat_mode": "general_chat"},
        )
        assert rejected.status_code == 200
        assert rejected.json()["admission_outcome"] == "resource_unavailable"
        assert rejected.json()["citations"] == []

    async with _client(tmp_path, allow_general=False) as (client, _):
        disabled = await client.post(
            API + "/rag/query",
            json={"question": "What is 2 + 2?", "chat_mode": "general_chat"},
        )
        assert disabled.status_code == 200
        assert "knowledge-base-only mode" in disabled.json()["answer"]
        assert disabled.json()["citations"] == []


async def test_capability_routing_inventory_models_resources_and_rsi(tmp_path: Path) -> None:
    calls: dict[str, int] = {}
    async with _client(tmp_path, calls=calls) as (client, _):
        # Empty repository reports no documents uploaded without calling Ollama.
        empty_inv = await client.post(
            API + "/rag/query", json={"question": "What documents are available?"}
        )
        assert empty_inv.status_code == 200
        assert "No documents have been uploaded" in empty_inv.json()["answer"]
        assert empty_inv.json()["grounding_type"] == "system_info"
        assert empty_inv.json()["citations"] == []
        assert calls == {}

        # Upload a document and verify inventory + chunk count.
        up = await client.post(
            API + "/documents",
            headers={"X-Filename": "notes.md"},
            content=b"EvoRAG stores chunks in SQLite WAL.",
        )
        assert up.status_code == 201
        inv = await client.post(API + "/rag/query", json={"question": "List my documents."})
        assert inv.status_code == 200
        assert "notes.md" in inv.json()["answer"]
        assert "Total stored chunks: 1" in inv.json()["answer"]
        assert inv.json()["citations"] == []

        chunks_q = await client.post(
            API + "/rag/query", json={"question": "How many chunks are stored?"}
        )
        assert chunks_q.status_code == 200
        assert "Total stored chunks: 1" in chunks_q.json()["answer"]

        # System resources & RSI status do not call Ollama at all.
        ram_q = await client.post(
            API + "/rag/query", json={"question": "How much RAM is available?"}
        )
        assert ram_q.status_code == 200
        assert "admission floor 3.0 GiB" in ram_q.json()["answer"]
        assert ram_q.json()["grounding_type"] == "system_info"

        rsi_q = await client.post(
            API + "/rag/query", json={"question": "What is the current RSI configuration?"}
        )
        assert rsi_q.status_code == 200
        assert "RSI status:" in rsi_q.json()["answer"]
        assert "/api/chat" not in calls

        # Model status queries /api/tags & /api/ps, never /api/chat.
        mdl_q = await client.post(
            API + "/rag/query", json={"question": "Which models are installed?"}
        )
        assert mdl_q.status_code == 200
        assert "Installed Ollama models" in mdl_q.json()["answer"]
        assert "/api/chat" not in calls

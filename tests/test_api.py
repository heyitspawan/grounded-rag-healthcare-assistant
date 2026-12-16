import pytest
from fastapi.testclient import TestClient

from rag.api import create_app
from rag.config import Settings
from rag.llm import LLMError
from rag.service import GroundedQAService

Q = {"query": "Are stamped signatures acceptable?"}
AUTH = {"X-API-Key": "secret"}


def client(llm=None):
    service = GroundedQAService(Settings(llm_provider="offline"), llm)
    return TestClient(create_app(service, "secret"))


def test_health():
    assert client().get("/health").json()["status"] == "ok"


def test_ask_returns_cited_answer():
    body = client().post("/ask", json=Q, headers=AUTH).json()
    assert body["status"] == "answered" and body["citations"]


@pytest.mark.parametrize("headers", [{}, {"X-API-Key": "wrong"}])
def test_requires_key(headers):
    assert client().post("/ask", json=Q, headers=headers).status_code == 401


@pytest.mark.parametrize("payload", [{}, {"query": ""}, {"query": "   "}, {"query": "x" * 1001}])
def test_rejects_invalid_input(payload):
    assert client().post("/ask", json=payload, headers=AUTH).status_code == 422


def test_model_failure_is_502():
    class Down:
        model = "down"

        def complete(self, messages, tools):
            raise LLMError("unavailable")

    assert client(Down()).post("/ask", json=Q, headers=AUTH).status_code == 502


def test_refuses_to_start_without_key():
    with pytest.raises(RuntimeError):
        create_app(GroundedQAService(Settings(llm_provider="offline")), "")

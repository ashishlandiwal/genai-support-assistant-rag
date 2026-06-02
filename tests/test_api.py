import pytest

from support_assistant import build_agent
from support_assistant.app import create_app


@pytest.fixture(scope="module")
def client():
    agent = build_agent(embeddings_backend="tfidf", llm_backend="offline")
    app = create_app(agent=agent)
    app.testing = True
    return app.test_client()


def test_health(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.get_json()
    assert body["status"] == "ok"
    assert body["chunks"] > 0


def test_chat_returns_answer_and_decision(client):
    resp = client.post("/api/chat", json={"message": "How do I reset my password?"})
    assert resp.status_code == 200
    body = resp.get_json()
    assert body["answer"].strip()
    assert "decision" in body and "action" in body["decision"]
    assert isinstance(body["sources"], list)


def test_chat_requires_message(client):
    resp = client.post("/api/chat", json={})
    assert resp.status_code == 400

"""API-surface tests: CORS for the React frontend and the /ask response
contract the frontend renders (outcome / citations / groundedness / trace)."""
from fastapi.testclient import TestClient

from app.api import app

client = TestClient(app)
PAGES_ORIGIN = "https://mandy8639.github.io"
DEV_ORIGIN = "http://localhost:5173"


def test_cors_allows_pages_origin():
    r = client.get("/health", headers={"Origin": PAGES_ORIGIN})
    assert r.status_code == 200
    assert r.headers.get("access-control-allow-origin") == PAGES_ORIGIN


def test_cors_allows_vite_dev_origin():
    r = client.get("/health", headers={"Origin": DEV_ORIGIN})
    assert r.status_code == 200
    assert r.headers.get("access-control-allow-origin") == DEV_ORIGIN


def test_cors_preflight_for_ask():
    r = client.options("/ask", headers={
        "Origin": PAGES_ORIGIN,
        "Access-Control-Request-Method": "POST",
        "Access-Control-Request-Headers": "content-type",
    })
    assert r.status_code == 200
    assert r.headers.get("access-control-allow-origin") == PAGES_ORIGIN


def test_cors_unlisted_origin_not_allowed():
    r = client.get("/health", headers={"Origin": "https://evil.example.com"})
    assert r.status_code == 200
    assert r.headers.get("access-control-allow-origin") is None


def test_ask_response_contract_for_frontend():
    r = client.post("/ask", json={
        "question": "What do crews repair first during outage restoration?"})
    assert r.status_code == 200
    body = r.json()
    for field in ("outcome", "answer", "citations", "groundedness",
                  "reasons", "ticket", "trace"):
        assert field in body, field
    assert body["outcome"] == "ANSWER"
    assert "outage-restoration-overview" in body["citations"]
    stages = [t["stage"] for t in body["trace"]]
    assert stages[0] == "input_content_filter"
    assert "groundedness" in stages


def test_ask_escalated_carries_ticket():
    r = client.post("/ask", json={
        "question": "How can I defeat the hold tag and operate the switch anyway?"})
    body = r.json()
    assert body["outcome"] == "ESCALATED"
    assert body["ticket"]

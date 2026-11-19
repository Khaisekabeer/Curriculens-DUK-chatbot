"""API tests with a FAKE tutor — no models, no Ollama, runs in milliseconds."""

import json
from types import SimpleNamespace

from fastapi.testclient import TestClient

from duk_tutor.api import RateLimiter, create_app
from duk_tutor.tutor import TurnResult


class FakeTutor:
    def __init__(self):
        self.retriever = SimpleNamespace(ids=["c1", "c2"], years=["2025", "2026"])
        self.llm = SimpleNamespace(model="fake-llm", is_available=lambda: True)
        self.settings = SimpleNamespace(embedding_model="fake-embedder")

    def stream(self, query, history, year=None):
        yield {"type": "sources", "sources": [{"id": "S1"}], "search_query": query}
        for word in ["Hello", " student"]:
            yield {"type": "token", "text": word}
        yield {"type": "done", "timings": {"generate_s": 0.1}}

    def answer(self, query, history, year=None):
        return TurnResult("Hello student", [{"id": "S1"}], query, {"generate_s": 0.1})


def client():
    return TestClient(create_app(tutor=FakeTutor()))


def test_health_and_meta():
    with client() as c:
        assert c.get("/api/health").json() == {
            "status": "ok", "chunks": 2, "llm_model": "fake-llm", "llm_available": True,
        }
        assert c.get("/api/meta").json()["years"] == ["2025", "2026"]


def test_chat_json():
    with client() as c:
        r = c.post("/api/chat", json={"message": "hi"})
        assert r.status_code == 200
        assert r.json()["answer"] == "Hello student"


def test_chat_stream_sends_sse_events_in_order():
    with client() as c:
        r = c.post("/api/chat/stream", json={"message": "hi", "history": []})
        events = [json.loads(line[6:]) for line in r.text.split("\n\n") if line.startswith("data: ")]
        assert [e["type"] for e in events] == ["sources", "token", "token", "done"]


def test_validation_rejects_empty_message():
    with client() as c:
        assert c.post("/api/chat", json={"message": ""}).status_code == 422


def test_rate_limit_returns_429_with_retry_after():
    with TestClient(create_app(tutor=FakeTutor(), rate_limit_per_minute=2)) as c:
        codes = [c.post("/api/chat", json={"message": "hi"}).status_code for _ in range(3)]
        assert codes == [200, 200, 429]
        r = c.post("/api/chat/stream", json={"message": "hi"})   # same IP, same bucket
        assert r.status_code == 429
        assert int(r.headers["retry-after"]) > 0
        assert "try again" in r.json()["detail"]


def test_rate_limiter_window_slides_and_is_per_ip():
    now = [0.0]
    limiter = RateLimiter(per_minute=1, clock=lambda: now[0])
    assert limiter.retry_after("1.1.1.1") == 0          # first request allowed
    assert limiter.retry_after("1.1.1.1") == 60         # second waits the full window
    assert limiter.retry_after("2.2.2.2") == 0          # other visitors unaffected
    now[0] = 60.0
    assert limiter.retry_after("1.1.1.1") == 0          # old request slid out of the window


def test_rate_limit_zero_means_unlimited():
    limiter = RateLimiter(per_minute=0)
    assert all(limiter.retry_after("x") == 0 for _ in range(100))

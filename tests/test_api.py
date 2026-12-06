"""Test FastAPI endpoints with TestClient — no network, all mocked."""

import io

import pytest
from fastapi.testclient import TestClient

from api import app


@pytest.fixture
def client():
    return TestClient(app)


@pytest.fixture
def sample_txt():
    return io.BytesIO(b"hello world\nhello again\n")


def test_health(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["version"] == "0.5.0"


def test_analyze_success(client, sample_txt):
    resp = client.post(
        "/analyze",
        files={"file": ("sample.txt", sample_txt, "text/plain")},
        data={"top_n": "5"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["line_count"] == 2
    assert data["word_count"] == 4
    assert data["path"] == "sample.txt"
    assert len(data["top_words"]) > 0


def test_analyze_empty_file(client):
    empty = io.BytesIO(b"")
    resp = client.post(
        "/analyze",
        files={"file": ("empty.txt", empty, "text/plain")},
    )
    assert resp.status_code == 400
    assert "empty" in resp.json()["detail"].lower()


def test_analyze_invalid_top_n(client, sample_txt):
    resp = client.post(
        "/analyze",
        files={"file": ("sample.txt", sample_txt, "text/plain")},
        data={"top_n": "1000"},
    )
    assert resp.status_code == 400
    assert "top_n" in resp.json()["detail"]


def test_ask_requires_question(client, sample_txt):
    resp = client.post(
        "/ask",
        files={"file": ("sample.txt", sample_txt, "text/plain")},
    )
    # Missing form field → FastAPI returns 422 (Unprocessable Entity)
    assert resp.status_code == 422


def test_agent_requires_question(client, sample_txt):
    resp = client.post(
        "/agent",
        files={"file": ("sample.txt", sample_txt, "text/plain")},
    )
    assert resp.status_code == 422


def test_agent_invalid_max_iterations(client, sample_txt):
    resp = client.post(
        "/agent",
        files={"file": ("sample.txt", sample_txt, "text/plain")},
        data={"question": "test", "max_iterations": "100"},
    )
    assert resp.status_code == 400
    assert "max_iterations" in resp.json()["detail"]


def test_summarize_empty_file(client):
    empty = io.BytesIO(b"")
    resp = client.post(
        "/summarize",
        files={"file": ("empty.txt", empty, "text/plain")},
    )
    assert resp.status_code == 400
    assert "empty" in resp.json()["detail"].lower()
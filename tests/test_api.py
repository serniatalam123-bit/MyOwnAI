from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app.api import ModelService, create_app, default_checkpoint


@pytest.fixture()
def client(checkpoint_path):
    service = ModelService(str(checkpoint_path), device="cpu")
    with TestClient(create_app(service)) as test_client:
        yield test_client


def test_index_serves_html(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "MyOwnAI" in response.text
    assert "/static/app.js" in response.text


def test_ui_assets_are_served(client):
    js = client.get("/static/app.js")
    css = client.get("/static/style.css")
    assert js.status_code == 200
    assert "/api/generate" in js.text
    assert "showError" in js.text
    assert css.status_code == 200
    assert "--bg" in css.text


def test_health(client):
    response = client.get("/api/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_model_status(client):
    response = client.get("/api/model/status")
    assert response.status_code == 200
    body = response.json()
    assert body["loaded"] is True
    assert body["step"] == 7
    assert body["device"] == "cpu"
    assert body["vocab_size"] > 0


def test_generate(client):
    response = client.post(
        "/api/generate",
        json={
            "prompt": "hello",
            "max_new_tokens": 5,
            "temperature": 0.0,
            "top_k": 0,
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["generated_tokens"] == 5
    assert isinstance(body["text"], str)
    assert body["full_text"].startswith("hello")
    assert "from scratch" in body["model"]


def test_generate_with_empty_prompt(client):
    response = client.post("/api/generate", json={"prompt": "", "max_new_tokens": 3})
    assert response.status_code == 200
    assert response.json()["generated_tokens"] == 3


@pytest.mark.parametrize(
    "payload",
    [
        {"max_new_tokens": 0},
        {"max_new_tokens": 513},
        {"temperature": 5},
        {"top_k": -1},
        {"prompt": "x" * 2001},
    ],
)
def test_invalid_inputs_are_rejected(client, payload):
    response = client.post("/api/generate", json=payload)
    assert response.status_code == 422


def test_missing_checkpoint_returns_503(tmp_path):
    service = ModelService(str(tmp_path / "nope.pt"), device="cpu")
    with TestClient(create_app(service)) as test_client:
        status = test_client.get("/api/model/status").json()
        assert status["loaded"] is False
        assert status["error"]

        response = test_client.post("/api/generate", json={"prompt": "hi"})
        assert response.status_code == 503
        assert "not" in response.json()["detail"].lower()


def test_default_checkpoint_uses_environment(monkeypatch, tmp_path):
    fake = tmp_path / "model.pt"
    fake.write_bytes(b"placeholder")
    monkeypatch.setenv("MYOWNAI_CHECKPOINT", str(fake))
    assert default_checkpoint() == str(fake)

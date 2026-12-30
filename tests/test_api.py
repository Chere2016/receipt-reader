"""Tests for the web service, with a fake extraction: no Ollama, GPU or Tesseract needed."""

import io

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from src import api
from src.extract import Result
from src.receipt import Item, Receipt

client = TestClient(api.app)
RECEIPT = Receipt(items=[Item(name="EGG TART", count="1", price="13,000")], total="Rp 13.000")


def png():
    """A tiny real PNG image."""
    buffer = io.BytesIO()
    Image.new("RGB", (40, 60), "white").save(buffer, format="PNG")
    return buffer.getvalue()


@pytest.fixture
def fake_extract(monkeypatch):
    """Replace the models: remember what was asked and return a fixed receipt."""
    calls = []

    def fake(path, method):
        calls.append((path.suffix, method, path.exists()))
        return Result(RECEIPT, seconds=0.5)

    monkeypatch.setattr(api.extraction, "extract", fake)
    return calls


def test_extract_returns_printed_values_and_numbers(fake_extract):
    response = client.post("/extract", files={"file": ("r.png", png(), "image/png")})
    assert response.status_code == 200
    body = response.json()
    assert body["receipt"]["total"] == "Rp 13.000" and body["amounts"]["total"] == 13000
    assert body["amounts"]["items"] == [["EGG TART", 1, 13000]]
    assert fake_extract == [(".png", "vision", True)]  # the image was on disk while the model read it


def test_method_can_be_chosen_and_is_checked(fake_extract):
    assert (
        client.post("/extract?method=hybrid", files={"file": ("r.png", png(), "image/png")}).status_code
        == 200
    )
    assert fake_extract[-1][1] == "hybrid"
    assert (
        client.post("/extract?method=magic", files={"file": ("r.png", png(), "image/png")}).status_code == 422
    )


def test_wrong_type_fake_image_and_too_large_are_refused(fake_extract, monkeypatch):
    assert client.post("/extract", files={"file": ("r.pdf", b"%PDF", "application/pdf")}).status_code == 415
    assert (
        client.post("/extract", files={"file": ("r.jpg", b"not an image", "image/jpeg")}).status_code == 400
    )
    monkeypatch.setattr(api, "MAX_BYTES", 10)
    assert client.post("/extract", files={"file": ("r.png", png(), "image/png")}).status_code == 413
    assert fake_extract == []  # no model was called for a bad upload


def test_a_model_failure_is_a_502(monkeypatch):
    monkeypatch.setattr(api.extraction, "extract", lambda p, m: Result(Receipt(items=[]), 1.0, "bad JSON"))
    response = client.post("/extract", files={"file": ("r.png", png(), "image/png")})
    assert response.status_code == 502 and "bad JSON" in response.json()["detail"]


def test_health_reports_ollama_down(monkeypatch):
    def down():
        raise ConnectionError("no ollama")

    monkeypatch.setattr(api.ollama, "list", down)
    assert client.get("/health").json() == {"status": "degraded", "ollama": False}

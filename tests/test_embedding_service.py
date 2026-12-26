import requests
import pytest

from components.embedding_lab.embedding_service import (
    EmbeddingServiceError,
    OllamaEmbeddingService,
)


class FakeResponse:
    status_code = 200

    def __init__(self, payload):
        self.payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self.payload


def test_successful_response_and_request_payload(monkeypatch):
    calls = []

    def post(url, **kwargs):
        calls.append((url, kwargs))
        return FakeResponse({"embeddings": [[0.1, 0.2, 0.3]]})

    monkeypatch.setattr(requests, "post", post)
    service = OllamaEmbeddingService(base_url="http://example.test/", model="custom")
    vector, metadata = service.embed_text("sample text")
    assert vector == [0.1, 0.2, 0.3]
    assert metadata["model"] == "custom"
    assert metadata["dimensions"] == 3
    assert metadata["latency_seconds"] >= 0
    assert calls[0][0] == "http://example.test/api/embed"
    assert calls[0][1]["json"] == {"model": "custom", "input": ["sample text"]}
    assert calls[0][1]["timeout"] == 120


def test_multiple_input_texts(monkeypatch):
    monkeypatch.setattr(requests, "post", lambda *args, **kwargs: FakeResponse(
        {"embeddings": [[1, 0], [0, 1]]}
    ))
    vectors, metadata = OllamaEmbeddingService().embed_texts(["one", "two"])
    assert vectors == [[1.0, 0.0], [0.0, 1.0]]
    assert metadata["dimensions"] == 2


def test_empty_input_rejected_without_request():
    with pytest.raises(ValueError, match="at least one"):
        OllamaEmbeddingService().embed_texts([])


@pytest.mark.parametrize("timeout", [0, -1, float("nan"), float("inf"), True, "30"])
def test_invalid_timeout_is_rejected(timeout):
    with pytest.raises(ValueError, match="timeout"):
        OllamaEmbeddingService(timeout=timeout)


def test_missing_model_http_error(monkeypatch):
    class MissingModelResponse(FakeResponse):
        status_code = 404

        def raise_for_status(self):
            raise requests.HTTPError("404")

    monkeypatch.setattr(requests, "post", lambda *args, **kwargs: MissingModelResponse(
        {"error": "model 'nomic-embed-text' not found"}
    ))
    with pytest.raises(EmbeddingServiceError, match="ollama pull nomic-embed-text"):
        OllamaEmbeddingService().embed_text("text")


def test_api_http_error(monkeypatch):
    class ErrorResponse(FakeResponse):
        status_code = 500

        def raise_for_status(self):
            raise requests.HTTPError("500")

    monkeypatch.setattr(requests, "post", lambda *args, **kwargs: ErrorResponse({"error": "server error"}))
    with pytest.raises(EmbeddingServiceError, match="HTTP error"):
        OllamaEmbeddingService().embed_text("text")


def test_timeout(monkeypatch):
    def timeout(*args, **kwargs):
        raise requests.Timeout()

    monkeypatch.setattr(requests, "post", timeout)
    with pytest.raises(EmbeddingServiceError, match="timeout"):
        OllamaEmbeddingService().embed_text("text")


def test_connection_failure(monkeypatch):
    def failure(*args, **kwargs):
        raise requests.ConnectionError()

    monkeypatch.setattr(requests, "post", failure)
    with pytest.raises(EmbeddingServiceError, match="connect to Ollama"):
        OllamaEmbeddingService().embed_text("text")


@pytest.mark.parametrize("payload", [{}, {"embeddings": []}, {"embeddings": [[1], [2]]}, None])
def test_malformed_response(payload, monkeypatch):
    monkeypatch.setattr(requests, "post", lambda *args, **kwargs: FakeResponse(payload))
    with pytest.raises(EmbeddingServiceError, match="invalid embedding response"):
        OllamaEmbeddingService().embed_text("text")


@pytest.mark.parametrize("vector", [[float("nan")], [float("inf")], ["bad"], [True]])
def test_invalid_vector_values(vector, monkeypatch):
    monkeypatch.setattr(requests, "post", lambda *args, **kwargs: FakeResponse({"embeddings": [vector]}))
    with pytest.raises(EmbeddingServiceError, match="invalid embedding response"):
        OllamaEmbeddingService().embed_text("text")


def test_embedding_value_outside_float_range_is_rejected(monkeypatch):
    monkeypatch.setattr(requests, "post", lambda *args, **kwargs: FakeResponse(
        {"embeddings": [[10 ** 1000]]}
    ))
    with pytest.raises(EmbeddingServiceError, match="invalid embedding response"):
        OllamaEmbeddingService().embed_text("text")

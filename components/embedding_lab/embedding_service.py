"""HTTP client for Ollama's embedding API."""

import logging
import math
import time

import requests


logger = logging.getLogger(__name__)


class EmbeddingServiceError(Exception):
    """Raised when an embedding request or response is invalid."""


class OllamaEmbeddingService:
    """Generate embeddings through Ollama's provider-neutral HTTP interface."""

    def __init__(self, base_url="http://localhost:11434", model="nomic-embed-text", timeout=120):
        if not isinstance(base_url, str) or not base_url.strip():
            raise ValueError("base_url must be a non-empty string.")
        if not isinstance(model, str) or not model.strip():
            raise ValueError("model must be a non-empty string.")
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("timeout must be a positive finite number of seconds.")
        self.base_url = base_url.rstrip("/")
        self.model = model.strip()
        self.timeout = timeout

    def embed_text(self, text):
        """Return one vector and response metadata."""
        vectors, metadata = self.embed_texts([text])
        return vectors[0], metadata

    def embed_texts(self, texts):
        """Return vectors and metadata for one or more texts."""
        if isinstance(texts, str):
            texts = [texts]
        if not isinstance(texts, (list, tuple)) or not texts:
            raise ValueError("Provide at least one non-empty text.")
        if any(not isinstance(text, str) or not text.strip() for text in texts):
            raise ValueError("Each input text must be a non-empty string.")

        logger.info("Embedding generation started: inputs=%d model=%s", len(texts), self.model)
        started = time.perf_counter()
        try:
            response = requests.post(
                self.base_url + "/api/embed",
                json={"model": self.model, "input": list(texts)},
                timeout=self.timeout,
            )
            response.raise_for_status()
            payload = response.json()
        except requests.Timeout as exc:
            logger.error("Embedding request timed out for model %s", self.model)
            raise EmbeddingServiceError(
                "Ollama did not respond before the timeout. Check that Ollama is running and try again."
            ) from exc
        except requests.ConnectionError as exc:
            logger.error("Could not connect to Ollama at %s", self.base_url)
            raise EmbeddingServiceError(
                "Could not connect to Ollama. Start Ollama and confirm its endpoint is reachable."
            ) from exc
        except requests.HTTPError as exc:
            logger.error("Ollama embedding API returned an HTTP error for model %s: %s", self.model, exc)
            detail = ""
            try:
                detail = response.json().get("error", "")
            except (ValueError, AttributeError):
                pass
            if detail and ("model" in detail.lower() and "not found" in detail.lower()):
                message = "The embedding model was not found. Run `ollama pull {}` and try again.".format(self.model)
            else:
                message = "Ollama returned an HTTP error ({}).{}".format(
                    response.status_code, " " + detail if detail else " Check Ollama and the model configuration."
                )
            raise EmbeddingServiceError(message) from exc
        except requests.RequestException as exc:
            logger.error("Embedding request failed for model %s: %s", self.model, exc)
            raise EmbeddingServiceError("The embedding request failed. Check Ollama and try again.") from exc

        latency = time.perf_counter() - started
        try:
            vectors = payload["embeddings"]
            if not isinstance(vectors, list) or len(vectors) != len(texts):
                raise ValueError("Response must contain one embedding for each input.")
            validated = []
            dimensions = None
            for vector in vectors:
                if not isinstance(vector, (list, tuple)) or not vector:
                    raise ValueError("Embedding vectors must be non-empty arrays.")
                values = []
                for value in vector:
                    if isinstance(value, bool) or not isinstance(value, (int, float)):
                        raise ValueError("Embedding vectors must contain numeric values.")
                    number = float(value)
                    if not math.isfinite(number):
                        raise ValueError("Embedding vectors must contain only finite values.")
                    values.append(number)
                if dimensions is None:
                    dimensions = len(values)
                elif len(values) != dimensions:
                    raise ValueError("Embedding vectors have inconsistent dimensions.")
                validated.append(values)
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            logger.error("Invalid embedding response from model %s: %s", self.model, exc)
            raise EmbeddingServiceError("Ollama returned an invalid embedding response: {}".format(exc)) from exc

        metadata = {"model": self.model, "dimensions": dimensions, "latency_seconds": latency}
        logger.info(
            "Embedding generation completed: model=%s dimensions=%d latency=%.3fs",
            self.model, dimensions, latency,
        )
        return validated, metadata

"""Qdrant server adapter tests using a mocked Qdrant client."""

from types import SimpleNamespace
from io import BytesIO
import hashlib

import fitz
import pytest
import requests

pytest.importorskip("qdrant_client")

from components.vector_database_lab.qdrant_service import (
    DEFAULT_QDRANT_URL,
    QdrantServiceError,
    QdrantVectorStore,
)
from components.embedding_lab.embedding_service import OllamaEmbeddingService
from components.rag_engineering.chunking import TextChunker
from components.rag_engineering.pdf_ingestion.extractor import PDFExtractor
from components.rag_engineering.text_cleaning.cleaner import TextCleaner


class FakeQdrantClient:
    def __init__(self, url):
        self.url = url
        self.collections = {}

    def get_collections(self):
        return SimpleNamespace(collections=[SimpleNamespace(name=name) for name in self.collections])

    def create_collection(self, collection_name, vectors_config):
        self.collections[collection_name] = {"config": vectors_config, "points": {}}

    def get_collection(self, name):
        collection = self.collections[name]
        return SimpleNamespace(
            config=SimpleNamespace(params=SimpleNamespace(vectors=collection["config"])),
            vectors_count=len(collection["points"]),
            points_count=len(collection["points"]),
        )

    def upsert(self, collection_name, points, wait):
        for point in points:
            self.collections[collection_name]["points"][point.id] = point

    def search(self, collection_name, query_vector, query_filter, limit, with_payload):
        points = list(self.collections[collection_name]["points"].values())
        if query_filter:
            points = [point for point in points if all(
                point.payload.get(condition.key) == condition.match.value
                for condition in query_filter.must
            )]
        ranked = sorted(
            points,
            key=lambda point: sum(a * b for a, b in zip(point.vector, query_vector)),
            reverse=True,
        )[:limit]
        return [
            SimpleNamespace(
                id=point.id,
                score=sum(a * b for a, b in zip(point.vector, query_vector)),
                payload=point.payload,
            )
            for point in ranked
        ]

    def delete(self, collection_name, points_selector, wait):
        for point_id in points_selector.points:
            self.collections[collection_name]["points"].pop(point_id, None)

    def delete_collection(self, collection_name):
        del self.collections[collection_name]


@pytest.fixture
def mocked_store(monkeypatch):
    clients = []

    def client_factory(url):
        client = FakeQdrantClient(url)
        clients.append(client)
        return client

    monkeypatch.setattr("components.vector_database_lab.qdrant_service.QdrantClient", client_factory)
    return QdrantVectorStore(), clients


def test_default_server_url_is_passed_to_qdrant_client(mocked_store):
    store, clients = mocked_store

    assert store.url == DEFAULT_QDRANT_URL
    assert clients[0].url == "http://localhost:6333"


def test_custom_server_url_is_passed_to_qdrant_client(monkeypatch):
    received = []

    def client_factory(url):
        received.append(url)
        return FakeQdrantClient(url)

    monkeypatch.setattr("components.vector_database_lab.qdrant_service.QdrantClient", client_factory)
    QdrantVectorStore("http://qdrant.example:6333/")

    assert received == ["http://qdrant.example:6333"]


def test_server_collection_insert_search_filter_statistics_and_delete(mocked_store):
    store, clients = mocked_store
    client = clients[0]
    assert store.health() == {"connected": True, "collections": 0}
    store.create_collection("foundry_handbook", 3, "Cosine")
    assert store.collection_names() == ["foundry_handbook"]
    count = store.insert(
        "foundry_handbook",
        [[1, 0, 0], [0, 1, 0]],
        [
            {"text": "Annual leave policy", "department": "people"},
            {"text": "Office locations", "department": "facilities"},
        ],
        ids=["leave", "office"],
    )
    assert count == 2
    info = store.collection_info("foundry_handbook")
    assert info["dimensions"] == 3
    assert info["points_count"] == 2

    hits, latency = store.search("foundry_handbook", [1, 0, 0], 2)
    assert hits[0]["id"] == "leave"
    assert hits[0]["score"] == pytest.approx(1.0)
    assert hits[0]["payload"]["text"] == "Annual leave policy"
    assert latency >= 0

    filtered, _ = store.search("foundry_handbook", [1, 0, 0], 2, "department", "facilities")
    assert [hit["id"] for hit in filtered] == ["office"]
    filtered_by_two_fields, _ = store.search(
        "foundry_handbook", [1, 0, 0], 2, "department", "people",
        required_filters={"text": "Annual leave policy"},
    )
    assert [hit["id"] for hit in filtered_by_two_fields] == ["leave"]
    store.delete_points("foundry_handbook", ["office"])
    assert store.collection_info("foundry_handbook")["points_count"] == 1
    store.delete_collection("foundry_handbook")
    assert store.collection_names() == []
    assert "jobs" not in client.collections


def test_jobs_collection_is_read_only(mocked_store):
    store, clients = mocked_store
    client = clients[0]
    store.create_collection("foundry_handbook", 2)
    store.insert("foundry_handbook", [[1, 0]], [{"text": "preserved"}], ids=["p1"])
    handbook_config = client.collections["foundry_handbook"]["config"]
    handbook_points = dict(client.collections["foundry_handbook"]["points"])
    client.collections["jobs"] = {"config": handbook_config, "points": dict(handbook_points)}

    with pytest.raises(ValueError, match="foundry_"):
        store.create_collection("jobs", 2)
    with pytest.raises(ValueError, match="foundry_"):
        store.insert("jobs", [[0, 1]], [{"text": "must not write"}])
    with pytest.raises(ValueError, match="foundry_"):
        store.delete_points("jobs", ["p1"])
    with pytest.raises(ValueError, match="foundry_"):
        store.delete_collection("jobs")

    assert list(client.collections["jobs"]["points"]) == ["p1"]
    assert store.collection_names() == ["foundry_handbook"]
    assert store.health() == {"connected": True, "collections": 1}


@pytest.mark.parametrize("name", ["", "foundry_has spaces", "foundry_" + "x" * 122, "foundry_../outside"])
def test_invalid_collection_name_rejected(mocked_store, name):
    store, _ = mocked_store
    with pytest.raises(ValueError, match="Collection name"):
        store.create_collection(name, 3)


def test_rejects_bad_dimensions_and_distance(mocked_store):
    store, _ = mocked_store
    with pytest.raises(ValueError, match="dimensions"):
        store.create_collection("foundry_handbook", 0)
    with pytest.raises(ValueError, match="Distance"):
        store.create_collection("foundry_handbook", 3, "Manhattan")


def test_non_foundry_collection_names_are_rejected_without_access(mocked_store):
    store, clients = mocked_store
    with pytest.raises(ValueError, match="foundry_"):
        store.collection_info("jobs")
    with pytest.raises(ValueError, match="foundry_"):
        store.search("jobs", [1], 1)
    assert clients[0].collections == {}


def test_rejects_vector_dimension_mismatch(mocked_store):
    store, _ = mocked_store
    store.create_collection("foundry_handbook", 3)
    with pytest.raises(ValueError, match="dimension"):
        store.insert("foundry_handbook", [[1, 2]], [{"text": "short"}])
    with pytest.raises(ValueError, match="dimension"):
        store.search("foundry_handbook", [1, 2], 1)


def test_rejects_invalid_vector_values(mocked_store):
    store, _ = mocked_store
    store.create_collection("foundry_handbook", 2)
    with pytest.raises(ValueError, match="finite"):
        store.insert("foundry_handbook", [[1, float("nan")]], [{"text": "invalid"}])


def test_connection_failure_is_reported(monkeypatch):
    def fail_open(url):
        raise RuntimeError("unavailable")

    monkeypatch.setattr("components.vector_database_lab.qdrant_service.QdrantClient", fail_open)
    with pytest.raises(QdrantServiceError, match="Could not connect to the Qdrant server"):
        QdrantVectorStore("http://localhost:6333")


def test_pdf_to_clean_chunks_embeddings_qdrant_and_filtered_top_k(monkeypatch):
    document = fitz.open()
    document.new_page().insert_text((72, 72), "Annual leave policy grants twenty days per year.", fontsize=14)
    document.new_page().insert_text((72, 72), "Office locations are listed in the facilities guide.", fontsize=14)
    pdf_bytes = document.tobytes()
    document_id = hashlib.sha256(pdf_bytes).hexdigest()
    extracted = PDFExtractor().extract_pages(pdf_bytes)
    cleaned = [dict(page, text=TextCleaner().clean(page["text"])) for page in extracted]
    chunks = TextChunker(chunk_size=1000, chunk_overlap=100).chunk_pages(cleaned, document_id)

    class EmbedResponse:
        def raise_for_status(self):
            return None

        def json(self):
            return {"embeddings": [[1.0, 0.0] if "leave" in text.lower() else [0.0, 1.0]
                                    for text in request_texts[-1]["input"]]}

    request_texts = []

    def embed_post(url, **kwargs):
        request_texts.append(kwargs["json"])
        return EmbedResponse()

    monkeypatch.setattr(requests, "post", embed_post)
    embeddings, metadata = OllamaEmbeddingService().embed_texts([chunk["text"] for chunk in chunks])
    assert metadata["dimensions"] == 2

    clients = []

    def client_factory(url):
        client = FakeQdrantClient(url)
        clients.append(client)
        return client

    monkeypatch.setattr("components.vector_database_lab.qdrant_service.QdrantClient", client_factory)
    store = QdrantVectorStore()
    store.create_collection("foundry_handbook_e2e", metadata["dimensions"], "Cosine")
    payloads = [dict(chunk, source="handbook.pdf", document_type="employee_handbook",
                     embedding_model="nomic-embed-text") for chunk in chunks]
    assert store.insert("foundry_handbook_e2e", embeddings, payloads) == 2

    query_vector, _ = OllamaEmbeddingService().embed_text("annual leave")
    hits, latency = store.search("foundry_handbook_e2e", query_vector, 2,
                                 "document_type", "employee_handbook",
                                 required_filters={"embedding_model": "nomic-embed-text"})
    assert latency >= 0
    assert hits[0]["payload"]["page_number"] == 1
    assert "Annual leave" in hits[0]["payload"]["text"]
    assert hits[0]["payload"]["document_id"] == document_id

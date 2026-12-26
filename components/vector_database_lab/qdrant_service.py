"""Qdrant server adapter used by the interactive vector database lab."""

import logging
import math
import re
import time
import uuid

from qdrant_client import QdrantClient
from qdrant_client.http import models


logger = logging.getLogger(__name__)
_COLLECTION_NAME = re.compile(r"^[a-zA-Z0-9_-]{1,128}$")
_COLLECTION_PREFIX = "foundry_"
DEFAULT_QDRANT_URL = "http://localhost:6333"
_DISTANCES = {
    "Cosine": models.Distance.COSINE,
    "Euclidean": models.Distance.EUCLID,
    "Dot": models.Distance.DOT,
}


class QdrantServiceError(Exception):
    """Raised when Qdrant cannot complete a validated lab operation."""


class QdrantVectorStore:
    """Manage lab collections on a Qdrant server."""

    def __init__(self, url=DEFAULT_QDRANT_URL):
        if not isinstance(url, str) or not url.strip():
            raise ValueError("Qdrant server URL must be a non-empty string.")
        self.url = url.strip().rstrip("/")
        try:
            self.client = QdrantClient(url=self.url)
            self.client.get_collections()
        except Exception as exc:
            logger.error("Qdrant server connection check failed (%s)", type(exc).__name__)
            raise QdrantServiceError(
                "Could not connect to the Qdrant server configured for this lab. Check that it is running and that the URL is correct."
            ) from exc
        logger.info("Connected to Qdrant server")

    def health(self):
        """Return basic local connection status."""
        try:
            collections = self.client.get_collections().collections
            owned = sum(item.name.startswith(_COLLECTION_PREFIX) for item in collections)
            return {"connected": True, "collections": owned}
        except Exception as exc:
            logger.error("Qdrant health check failed (%s)", type(exc).__name__)
            raise QdrantServiceError("Qdrant health check failed.") from exc

    @staticmethod
    def validate_collection_name(name):
        if not isinstance(name, str) or not _COLLECTION_NAME.fullmatch(name):
            raise ValueError("Collection name must use 1–128 letters, numbers, underscores or hyphens.")
        if not name.startswith(_COLLECTION_PREFIX):
            raise ValueError("Foundry collection names must start with 'foundry_'.")

    @staticmethod
    def _ensure_foundry_owned(name):
        # Keep this check at every operation boundary so a caller cannot use
        # the service to inspect or mutate a collection owned by another app.
        if not name.startswith(_COLLECTION_PREFIX):
            raise ValueError("Only Foundry-owned collections can be managed in this lab.")

    def collection_names(self):
        try:
            return sorted(
                item.name for item in self.client.get_collections().collections
                if item.name.startswith(_COLLECTION_PREFIX)
            )
        except Exception as exc:
            logger.error("Could not list Qdrant collections (%s)", type(exc).__name__)
            raise QdrantServiceError("Could not list collections.") from exc

    def create_collection(self, name, dimensions, distance="Cosine"):
        self.validate_collection_name(name)
        self._ensure_foundry_owned(name)
        if isinstance(dimensions, bool) or not isinstance(dimensions, int) or dimensions <= 0:
            raise ValueError("Vector dimensions must be a positive integer.")
        if distance not in _DISTANCES:
            raise ValueError("Distance must be Cosine, Euclidean or Dot.")
        try:
            if name in self.collection_names():
                raise ValueError("That collection already exists.")
            self.client.create_collection(
                collection_name=name,
                vectors_config=models.VectorParams(size=dimensions, distance=_DISTANCES[distance]),
            )
            logger.info("Created Qdrant collection: name=%s dimensions=%d distance=%s", name, dimensions, distance)
        except ValueError:
            raise
        except Exception as exc:
            logger.error("Qdrant collection creation failed: name=%s error=%s", name, type(exc).__name__)
            raise QdrantServiceError("Could not create the collection. Check the Qdrant server and configuration.") from exc

    def collection_info(self, name):
        self.validate_collection_name(name)
        self._ensure_foundry_owned(name)
        try:
            info = self.client.get_collection(name)
            config = info.config.params.vectors
            if isinstance(config, dict):
                vector_config = next(iter(config.values()))
            else:
                vector_config = config
            return {"name": name, "vectors_count": info.vectors_count or 0,
                    "points_count": info.points_count or 0, "dimensions": vector_config.size,
                    "distance": vector_config.distance.value}
        except Exception as exc:
            logger.error("Could not read Qdrant collection information: name=%s error=%s", name, type(exc).__name__)
            raise QdrantServiceError("Could not read collection statistics.") from exc

    @staticmethod
    def _validate_vector(vector):
        if not isinstance(vector, (list, tuple)) or not vector:
            raise ValueError("Each embedding must be a non-empty numeric vector.")
        checked = []
        for value in vector:
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                raise ValueError("Embedding values must be finite numbers.")
            checked.append(float(value))
        return checked

    def insert(self, name, vectors, payloads, ids=None):
        self.validate_collection_name(name)
        self._ensure_foundry_owned(name)
        if not isinstance(vectors, (list, tuple)) or not isinstance(payloads, (list, tuple)):
            raise ValueError("Vectors and payloads must be lists or tuples.")
        if not vectors or len(vectors) != len(payloads):
            raise ValueError("Provide the same non-zero number of vectors and payloads.")
        if ids is not None and (not isinstance(ids, (list, tuple)) or len(ids) != len(vectors)):
            raise ValueError("Provide one point ID for each vector, or omit IDs.")
        config = self.collection_info(name)
        points = []
        for index, (vector, payload) in enumerate(zip(vectors, payloads)):
            vector = self._validate_vector(vector)
            if len(vector) != config["dimensions"]:
                raise ValueError("Embedding dimension does not match the collection configuration.")
            if not isinstance(payload, dict):
                raise ValueError("Each metadata payload must be a dictionary.")
            point_id = ids[index] if ids is not None else None
            points.append(models.PointStruct(id=point_id if point_id is not None else uuid.uuid4().hex,
                                             vector=vector, payload=payload))
        try:
            self.client.upsert(collection_name=name, points=points, wait=True)
            logger.info("Inserted points into Qdrant: collection=%s count=%d", name, len(points))
            return len(points)
        except Exception as exc:
            logger.error("Qdrant insert failed: collection=%s count=%d error=%s",
                         name, len(points), type(exc).__name__)
            raise QdrantServiceError("Could not insert embeddings into the collection.") from exc

    def search(self, name, vector, limit=5, filter_key=None, filter_value=None,
               required_filters=None):
        self.validate_collection_name(name)
        self._ensure_foundry_owned(name)
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 100:
            raise ValueError("Top-K must be an integer from 1 to 100.")
        vector = self._validate_vector(vector)
        config = self.collection_info(name)
        if len(vector) != config["dimensions"]:
            raise ValueError("Query dimension does not match the collection configuration.")
        conditions = []
        if filter_key:
            if not isinstance(filter_key, str) or not filter_key.strip():
                raise ValueError("Filter key must be a non-empty string.")
            conditions.append(models.FieldCondition(
                key=filter_key.strip(), match=models.MatchValue(value=filter_value)
            ))
        if required_filters is not None:
            if not isinstance(required_filters, dict):
                raise ValueError("Required metadata filters must be a dictionary.")
            for key, value in required_filters.items():
                if not isinstance(key, str) or not key.strip():
                    raise ValueError("Required metadata filter keys must be non-empty strings.")
                conditions.append(models.FieldCondition(
                    key=key.strip(), match=models.MatchValue(value=value)
                ))
        query_filter = models.Filter(must=conditions) if conditions else None
        started = time.perf_counter()
        try:
            hits = self.client.search(collection_name=name, query_vector=vector, query_filter=query_filter,
                                      limit=limit, with_payload=True)
            elapsed = time.perf_counter() - started
            logger.info("Qdrant search completed: collection=%s top_k=%d hits=%d latency_ms=%.2f",
                        name, limit, len(hits), elapsed * 1000)
            return [{"id": hit.id, "score": hit.score, "payload": hit.payload or {}} for hit in hits], elapsed
        except Exception as exc:
            logger.error("Qdrant search failed: collection=%s error=%s", name, type(exc).__name__)
            raise QdrantServiceError("Could not search this collection.") from exc

    def delete_points(self, name, point_ids):
        self.validate_collection_name(name)
        self._ensure_foundry_owned(name)
        if not point_ids:
            raise ValueError("Select at least one point to delete.")
        try:
            self.client.delete(collection_name=name, points_selector=models.PointIdsList(points=point_ids), wait=True)
            logger.info("Deleted Qdrant points: collection=%s count=%d", name, len(point_ids))
        except Exception as exc:
            logger.error("Qdrant point deletion failed: collection=%s error=%s", name, type(exc).__name__)
            raise QdrantServiceError("Could not delete selected points.") from exc

    def delete_collection(self, name):
        self.validate_collection_name(name)
        self._ensure_foundry_owned(name)
        try:
            self.client.delete_collection(name)
            logger.info("Deleted Qdrant collection: name=%s", name)
        except Exception as exc:
            logger.error("Qdrant collection deletion failed: name=%s error=%s", name, type(exc).__name__)
            raise QdrantServiceError("Could not delete the collection.") from exc

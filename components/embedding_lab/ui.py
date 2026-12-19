"""Streamlit interface for exploring text embeddings."""

import logging

import streamlit as st

from components.embedding_lab.embedding_service import (
    EmbeddingServiceError,
    OllamaEmbeddingService,
)
from components.embedding_lab.similarity import (
    cosine_distance,
    cosine_similarity,
    dot_product,
    euclidean_distance,
    is_unit_normalized,
    l2_norm,
    manhattan_distance,
    normalize_vector,
)


logger = logging.getLogger(__name__)


def _metric_rows(vector_a, vector_b):
    """Build presentation rows while metric helpers log calculation details."""
    return [
        {"Metric": "Cosine similarity", "Value": "{:.6f}".format(cosine_similarity(vector_a, vector_b)),
         "Interpretation": "Higher means directions are more aligned (−1 to 1)."},
        {"Metric": "Cosine distance", "Value": "{:.6f}".format(cosine_distance(vector_a, vector_b)),
         "Interpretation": "Lower means directions are more aligned (0 to 2)."},
        {"Metric": "Euclidean distance (L2)", "Value": "{:.6f}".format(euclidean_distance(vector_a, vector_b)),
         "Interpretation": "Lower means smaller straight-line separation."},
        {"Metric": "Manhattan distance (L1)", "Value": "{:.6f}".format(manhattan_distance(vector_a, vector_b)),
         "Interpretation": "Lower means fewer total absolute coordinate differences."},
        {"Metric": "Dot product", "Value": "{:.6f}".format(dot_product(vector_a, vector_b)),
         "Interpretation": "Depends on both direction and vector magnitudes."},
    ]


def render_embedding_lab():
    st.header("Embeddings Lab")
    st.write("Turn text into vectors and explore how their directions compare.")
    service = OllamaEmbeddingService()

    st.subheader("Generate Embeddings")
    text = st.text_area("Text to embed", key="embedding_single_text")
    if st.button("Generate embedding", type="primary"):
        try:
            vector, metadata = service.embed_text(text)
            st.session_state["embedding_single_result"] = (vector, metadata)
        except (EmbeddingServiceError, ValueError) as exc:
            st.error(str(exc))
    result = st.session_state.get("embedding_single_result")
    if result:
        vector, metadata = result
        cols = st.columns(3)
        cols[0].metric("Model", metadata["model"])
        cols[1].metric("Vector dimensions", metadata["dimensions"])
        cols[2].metric("Generation latency", "{:.3f} s".format(metadata["latency_seconds"]))
        st.caption("First 10 vector values")
        st.code(str(vector[:10]))
        with st.expander("Complete embedding vector"):
            st.code(str(vector))

    st.subheader("Vector Similarity & Distance Metrics")
    st.write("Compare two texts using five metrics over their raw embedding vectors.")
    col1, col2 = st.columns(2)
    text_a = col1.text_area("First text", key="embedding_compare_a")
    text_b = col2.text_area("Second text", key="embedding_compare_b")
    compare_normalized = st.checkbox(
        "Also compare L2-normalized vectors (educational experiment)",
        key="embedding_compare_normalized",
    )
    if st.button("Generate embeddings and compare metrics"):
        # A new attempt invalidates old output, including if embedding or metric
        # calculation fails. Successful results remain in session state on reruns.
        st.session_state.pop("embedding_similarity_result", None)
        try:
            vectors, metadata = service.embed_texts([text_a, text_b])
            vector_a, vector_b = vectors
            logger.info("Embedding metrics requested: dimensions=%d normalized_comparison=%s",
                        metadata["dimensions"], compare_normalized)
            result = {
                "vectors": vectors,
                "metadata": metadata,
                "rows": _metric_rows(vector_a, vector_b),
                "norms": (l2_norm(vector_a), l2_norm(vector_b)),
                "unit": (is_unit_normalized(vector_a), is_unit_normalized(vector_b)),
                "normalized_rows": None,
            }
            if compare_normalized:
                result["normalized_rows"] = _metric_rows(
                    normalize_vector(vector_a), normalize_vector(vector_b)
                )
            st.session_state["embedding_similarity_result"] = result
            logger.info("Embedding metrics completed: dimensions=%d", metadata["dimensions"])
        except (EmbeddingServiceError, ValueError) as exc:
            logger.error("Embedding metric comparison failed: %s", exc)
            st.error(str(exc))
    comparison = st.session_state.get("embedding_similarity_result")
    if comparison:
        metadata = comparison["metadata"]
        st.caption("Model: {} · {} dimensions".format(metadata["model"], metadata["dimensions"]))
        st.table([
            {"Vector": "First text", "Dimensions": metadata["dimensions"],
             "L2 norm": "{:.6f}".format(comparison["norms"][0]),
             "Unit-normalized (tolerance 1e-6)": "Yes" if comparison["unit"][0] else "No"},
            {"Vector": "Second text", "Dimensions": metadata["dimensions"],
             "L2 norm": "{:.6f}".format(comparison["norms"][1]),
             "Unit-normalized (tolerance 1e-6)": "Yes" if comparison["unit"][1] else "No"},
        ])
        st.markdown("**Raw embeddings**")
        st.table(comparison["rows"])
        if comparison["normalized_rows"] is not None:
            st.markdown("**After L2 normalization**")
            st.table(comparison["normalized_rows"])
        st.info("A high similarity score does not automatically mean a passage is relevant. Relevance depends on the query, task, model, and surrounding context; there is no universal score threshold.")

    st.subheader("Learn about embeddings")
    st.markdown(
        """
        - **An embedding** is a numeric representation of text produced by a model. Texts with related learned meanings can have vectors with similar directions.
        - **Dimensions** are the number of numeric coordinates in a vector. The model determines this size; this lab detects it from each API response.
        - **Cosine similarity** focuses on direction (the angle), so scaling either non-zero vector does not change the score.
        - **Euclidean distance** is straight-line distance between vector endpoints. **Manhattan distance** adds the absolute difference along each coordinate.
        - **Dot product** combines alignment and magnitudes. After L2 normalization, each vector has length 1, so the dot product equals cosine similarity.
        - **Normalization is optional.** This lab shows the raw values first so you can compare how unit-length vectors change distance and dot-product results.
        - **Similarity is not relevance.** A close vector match may still fail to answer a user's question or meet an application's needs; assess results in context.
        - **Use the same embedding model** for vectors being compared. Different models can create different coordinate spaces, so their vectors are not directly comparable.
        """
    )

"""Streamlit interface for the Qdrant server vector database lab."""

import hashlib
import logging
import uuid

import streamlit as st

from components.embedding_lab.embedding_service import EmbeddingServiceError, OllamaEmbeddingService
from components.rag_engineering.chunking import TextChunker
from components.rag_engineering.pdf_ingestion.ui import _process_pdf
from components.vector_database_lab.qdrant_service import (
    DEFAULT_QDRANT_URL,
    QdrantServiceError,
    QdrantVectorStore,
)


logger = logging.getLogger(__name__)


@st.cache_resource
def _store(url):
    return QdrantVectorStore(url)


def render_vector_database_lab():
    st.header("🗃️ Qdrant Vector Database Lab")
    st.write(
        "Follow an Employee Handbook through PDF extraction, chunking, Ollama embeddings, "
        "Qdrant storage, and semantic Top-K search. This lab demonstrates retrieval only; "
        "it does not generate an answer with an LLM."
    )

    with st.sidebar.expander("Qdrant and embedding settings", expanded=True):
        server_url = st.text_input("Qdrant server URL", value=DEFAULT_QDRANT_URL, key="qdrant_server_url")
        ollama_url = st.text_input("Ollama URL", value="http://localhost:11434", key="qdrant_ollama_url")
        model = st.text_input("Embedding model", value="nomic-embed-text", key="qdrant_model")
    try:
        store = _store(server_url)
        health = store.health()
        st.success("Connected to Qdrant server")
        st.caption("{} collection(s) available on this server.".format(health["collections"]))
        created_message = st.session_state.pop("qdrant_created_message", None)
        if created_message:
            st.success(created_message)
    except (QdrantServiceError, ValueError) as exc:
        st.error(str(exc))
        st.info("Confirm that Qdrant is running and that the server URL is reachable from this app.")
        return

    uploaded_file = st.file_uploader("Upload an Employee Handbook PDF", type=["pdf"], key="qdrant_handbook")
    chunks = []
    document_id = None
    if uploaded_file is not None:
        raw = uploaded_file.getvalue()
        document_id = hashlib.sha256(raw).hexdigest()
        try:
            _, _, pages = _process_pdf(raw)
            chunks = TextChunker(chunk_size=1000, chunk_overlap=150).chunk_pages(pages, document_id)
            st.success("Prepared {} handbook chunk(s) from {} page(s).".format(len(chunks), len(pages)))
            st.caption("Each stored payload includes document ID, page, chunk index, offsets, extraction method, and chunk text.")
            if chunks:
                with st.expander("Preview handbook chunks"):
                    for chunk in chunks[:5]:
                        st.markdown("**Page {} · chunk {}**".format(chunk["page_number"], chunk["chunk_index"]))
                        st.write(chunk["text"])
        except Exception as exc:
            logger.exception("Employee Handbook PDF preparation failed")
            st.error("Could not process this PDF: {}".format(exc))

    st.subheader("1. Configure a collection")
    st.write("A collection stores vectors with one fixed dimension and distance metric. The dimension is detected from Ollama's actual embedding response.")
    with st.form("qdrant_create_collection"):
        col1, col2 = st.columns(2)
        collection_name = col1.text_input("Collection name", value="foundry_employee_handbook",
                                         help="Foundry collections must start with foundry_.")
        distance = col2.selectbox("Distance metric", ["Cosine", "Euclidean", "Dot"])
        create = st.form_submit_button("Create collection from handbook", type="primary", disabled=not chunks)
    if create:
        try:
            _, embedding_info = OllamaEmbeddingService(ollama_url, model).embed_text(chunks[0]["text"])
            store.create_collection(collection_name.strip(), embedding_info["dimensions"], distance)
            st.session_state["qdrant_collection_preference"] = collection_name.strip()
            st.session_state["qdrant_created_message"] = "Created {} with {} dimensions and {} distance.".format(
                collection_name.strip(), embedding_info["dimensions"], distance
            )
            st.rerun()
        except (EmbeddingServiceError, QdrantServiceError, ValueError) as exc:
            st.error(str(exc))

    try:
        names = store.collection_names()
    except QdrantServiceError as exc:
        st.error(str(exc))
        st.info("Check that the Qdrant server is running and reachable at the configured URL.")
        return
    if not names:
        st.info("Create a collection after uploading a handbook PDF to continue.")
        return
    active_collection = st.session_state.get("qdrant_collection_preference")
    if active_collection and active_collection not in names:
        st.session_state.pop("qdrant_collection_preference", None)
        active_collection = None
    selected_index = names.index(active_collection) if active_collection in names else 0
    selected = st.selectbox("Active collection", names, index=selected_index)
    try:
        info = store.collection_info(selected)
        metric_cols = st.columns(4)
        metric_cols[0].metric("Stored vectors", info["vectors_count"])
        metric_cols[1].metric("Points", info["points_count"])
        metric_cols[2].metric("Dimensions", info["dimensions"])
        metric_cols[3].metric("Distance", info["distance"].title())
    except QdrantServiceError as exc:
        st.error(str(exc))
        return

    st.subheader("2. Insert handbook chunks")
    st.write("Each chunk is embedded independently. Qdrant stores its vector alongside searchable source metadata.")
    if st.button("Embed and insert all handbook chunks", disabled=not chunks, key="qdrant_insert"):
        try:
            service = OllamaEmbeddingService(ollama_url, model)
            vectors, _ = service.embed_texts([chunk["text"] for chunk in chunks])
            payloads = [{key: value for key, value in chunk.items() if key != "text"} for chunk in chunks]
            point_ids = []
            for chunk, payload in zip(chunks, payloads):
                payload["text"] = chunk["text"]
                payload["source"] = uploaded_file.name
                payload["document_type"] = "employee_handbook"
                payload["embedding_model"] = model.strip()
                point_ids.append(str(uuid.uuid5(
                    uuid.NAMESPACE_URL,
                    "{}:{}:{}:{}".format(document_id, model.strip(),
                                         chunk["page_number"], chunk["chunk_index"]),
                )))
            inserted = store.insert(selected, vectors, payloads, ids=point_ids)
            st.success("Inserted {} handbook chunks.".format(inserted))
            st.rerun()
        except (EmbeddingServiceError, QdrantServiceError, ValueError) as exc:
            st.error(str(exc))

    st.subheader("3. Semantic search")
    st.write("The query is embedded with the same Ollama model. Qdrant ranks stored vectors using the collection's distance metric and returns the closest chunks.")
    with st.form("qdrant_search"):
        query = st.text_input("Question", value="How much annual leave do employees receive?")
        top_k = st.slider("Top-K results", min_value=1, max_value=20, value=5)
        filter_on = st.checkbox("Filter by metadata")
        filter_col1, filter_col2 = st.columns(2)
        filter_key = filter_col1.text_input("Metadata field", value="document_type", disabled=not filter_on)
        filter_value = filter_col2.text_input("Exact field value", value="employee_handbook", disabled=not filter_on)
        search = st.form_submit_button("Search collection", type="primary", disabled=info["points_count"] == 0)
    if search:
        try:
            query_vector, _ = OllamaEmbeddingService(ollama_url, model).embed_text(query)
            hits, latency = store.search(
                selected, query_vector, top_k,
                filter_key.strip() if filter_on else None,
                filter_value if filter_on else None,
                required_filters={"embedding_model": model.strip()},
            )
            st.metric("Qdrant search latency", "{:.2f} ms".format(latency * 1000))
            if not hits:
                st.info("No points matched this query and metadata filter.")
            for rank, hit in enumerate(hits, start=1):
                payload = hit["payload"]
                with st.expander("#{} · score {:.6f} · {}".format(rank, hit["score"], hit["id"]), expanded=(rank == 1)):
                    st.write(payload.get("text", "No chunk text stored."))
                    st.json({key: value for key, value in payload.items() if key != "text"})
        except (EmbeddingServiceError, QdrantServiceError, ValueError) as exc:
            st.error(str(exc))

    st.subheader("4. Delete data")
    st.caption("Deleting a point removes one stored vector. Deleting a collection permanently removes all of its vectors and metadata.")
    delete_col1, delete_col2 = st.columns(2)
    with delete_col1:
        point_id = st.text_input("Point ID to delete", key="qdrant_point_id")
        if st.button("Delete point", disabled=not point_id.strip()):
            try:
                store.delete_points(selected, [point_id.strip()])
                st.success("Point deletion requested.")
                st.rerun()
            except (QdrantServiceError, ValueError) as exc:
                st.error(str(exc))
    with delete_col2:
        confirm_delete = st.checkbox("I understand this deletes the entire collection", key="qdrant_confirm_collection_delete")
        if st.button("Delete collection", disabled=not confirm_delete):
            try:
                store.delete_collection(selected)
                st.session_state.pop("qdrant_collection_preference", None)
                st.success("Collection deleted.")
                st.rerun()
            except (QdrantServiceError, ValueError) as exc:
                st.error(str(exc))

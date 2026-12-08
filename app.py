
import streamlit as st

from components.rag_engineering.pdf_ingestion.ui import (
    render_pdf_ingestion_lab
)

st.set_page_config(
    page_title="AI Systems Foundry",
    page_icon="🧪",
    layout="wide"
)

st.title("🧪 AI Systems Foundry")

st.sidebar.title("AI Engineering Playground")

selected_lab = st.sidebar.selectbox(
    "Select Experiment",
    [
        "PDF Ingestion",
        "Text Processing",
        "Chunking",
        "Embeddings",
        "Vector Database",
        "Retrieval",
        "RAG Generation"
    ]
)

if selected_lab == "PDF Ingestion":
    render_pdf_ingestion_lab()

else:
    st.info(f"{selected_lab} is coming soon.")


import streamlit as st
from components.llm_sampling_lab.ui import render_sampling_lab
from components.embedding_lab.ui import render_embedding_lab

from components.rag_engineering.pdf_ingestion.ui import (
    render_pdf_ingestion_lab
)

import logging

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    force=False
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
        "RAG Generation",
        "LLM Sampling Lab"
    ]
)

if selected_lab == "PDF Ingestion":
    render_pdf_ingestion_lab()
elif selected_lab == "LLM Sampling Lab":
    render_sampling_lab()
elif selected_lab == "Embeddings":
    render_embedding_lab()
elif selected_lab == "Chunking":
    render_pdf_ingestion_lab()

else:
    st.info(f"{selected_lab} is coming soon.")


import streamlit as st
from components.llm_sampling_lab.ui import render_sampling_lab
from components.embedding_lab.ui import render_embedding_lab
from components.vector_database_lab.ui import render_vector_database_lab

from components.rag_engineering.pdf_ingestion.ui import (
    render_pdf_ingestion_lab
)

import logging

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    force=False
)
logging.getLogger("httpx").setLevel(logging.WARNING)
st.set_page_config(
    page_title="AI Systems Foundry",
    page_icon="🧪",
    layout="wide"
)

st.title("🧪 AI Systems Foundry")

st.sidebar.title("AI Engineering Playground")

with st.sidebar.container(key="lab_navigation"):
    st.markdown(
        """<style>
        .st-key-lab_navigation [data-testid="stSelectbox"] {
            box-sizing: border-box;
            min-width: 0;
            width: 100%;
        }
        .st-key-lab_navigation [data-baseweb="select"] {
            min-width: 0;
            width: 100%;
        }
        .st-key-lab_navigation [data-baseweb="select"] > div {
            box-sizing: border-box;
            align-items: center;
            min-height: 2.5rem;
            width: 100%;
        }
        .st-key-lab_navigation [data-baseweb="select"] span {
            overflow: hidden;
            text-overflow: ellipsis;
            white-space: nowrap;
        }
        [data-baseweb="menu"] [role="option"] {
            overflow: hidden;
            text-overflow: ellipsis;
            white-space: nowrap;
        }
        </style>""",
        unsafe_allow_html=True,
    )
    selected_lab = st.selectbox(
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
        ],
        key="lab_navigation_select",
    )

if selected_lab == "PDF Ingestion":
    render_pdf_ingestion_lab()
elif selected_lab == "LLM Sampling Lab":
    render_sampling_lab()
elif selected_lab == "Embeddings":
    render_embedding_lab()
elif selected_lab == "Chunking":
    render_pdf_ingestion_lab()
elif selected_lab == "Vector Database":
    render_vector_database_lab()

else:
    st.info(f"{selected_lab} is coming soon.")

<div align="center">
  <img src="https://capsule-render.vercel.app/api?type=rect&color=0:172554,50:3730A3,100:6D28D9&height=120&section=header&text=AI%20Systems%20Foundry&fontSize=32&fontColor=FFFFFF&animation=fadeIn&fontAlignY=50&desc=Explore%20%7C%20Experiment%20%7C%20Build%20AI&descAlignY=75&descSize=13" width="100%" />

  <br/>

  <h3>Explore. Experiment. Learn AI by Doing.</h3>

  <p>
    An open-source playground for understanding and building modern AI systems.
    <br/>
    From LLM fundamentals and document processing to RAG, embeddings,
    vector databases and agentic AI.
  </p>

  <p>
    <i>Learn at your own pace. Experiment with real tools. Build practical AI engineering skills.</i>
  </p>
</div>
---

## Table of Contents

1. [Project Overview](#project-overview)
2. [Explore the Labs](#explore-the-labs)
3. [Getting Started](#getting-started)
4. [Prerequisites and Required Dependencies](#prerequisites-and-required-dependencies)
5. [System Requirements](#system-requirements)
6. [Technology Stack](#technology-stack)
7. [Project Structure](#project-structure)
8. [Architecture and Data Flow](#architecture-and-data-flow)
9. [What We're Building / Roadmap](#what-were-building--roadmap)
10. [Who Is This For?](#who-is-this-for)
11. [Contributing](#contributing)

## Project Overview

AI Systems Foundry is an open-source, hands-on playground for learning how AI systems work. Its Streamlit labs let you inspect document processing, embeddings, vector search, and LLM sampling in small steps. The project is designed for beginners and intermediate learners, and it is also useful to experienced engineers who want a compact place to experiment.

Implemented labs run locally where possible. Ollama provides local text embeddings, and the vector database lab connects to a Qdrant server. The current project does not generate RAG answers or provide a completed retrieval evaluation system.

## Explore the Labs

| Lab | Purpose | Technologies | Status |
|---|---|---|---|
| PDF ingestion and OCR | Extract text page by page from digital, scanned, or mixed PDFs | PyMuPDF, Tesseract OCR, pytesseract, Pillow | Completed |
| Text cleaning | Normalize Unicode and whitespace while retaining paragraphs and headings | Python, regular expressions | Completed; exposed with PDF ingestion |
| Chunking | Split cleaned pages into overlapping passages with source offsets and page metadata | Python recursive character chunker | Completed |
| Embeddings | Generate Ollama vectors and compare cosine, Euclidean, Manhattan, and dot-product metrics | Ollama, `nomic-embed-text`, NumPy | Completed |
| Vector database | Store handbook chunks in Foundry-owned Qdrant collections and run filtered Top-K search | Qdrant server, `qdrant-client`, Ollama | Implemented; requires running Qdrant and Ollama services |
| LLM sampling | Experiment with temperature, Top-K, and Top-P controls using a fixed token example | Streamlit, pandas | Completed; educational simulator, not a live model connection |
| Retrieval lab | Explore retrieval behavior as a standalone lab | Planned | Planned |
| RAG generation | Build answers from retrieved context | Planned | Planned |
| Text processing standalone lab | Provide a dedicated navigation experience for cleaning | Planned; cleaning currently runs in PDF ingestion | Planned |

### Embeddings lab

The lab displays the model, detected vector dimensions, request latency, and vector values. It compares two inputs using cosine similarity and distance, Euclidean distance, Manhattan distance, and dot product. It also reports L2 norms and can compare vectors after normalization. Similarity is not a guarantee of relevance, and there is no universal score threshold.

### Qdrant vector database lab

The lab prepares a handbook PDF with the same extraction, cleaning, and chunking code used by the PDF lab. Ollama returns the actual vector dimensions used to create a collection. Each chunk is stored with source page, offsets, document ID, extraction method, and text. Search embeds the query with the configured model and sends it to Qdrant, with optional exact metadata filtering. This is retrieval only; answer generation is not implemented.

Foundry collections use the `foundry_` prefix. The UI lists and manages only those collections. Configure the Qdrant URL in the lab (default `http://localhost:6333`). The lab does not start a Docker container.

The server lab does not read, migrate, or delete a pre-existing `.qdrant_lab` directory.

## Getting Started

These steps use Ubuntu/Linux commands and the project's Python 3.8-compatible environment. Install Docker, Python, and Git using the instructions for your operating system if they are not already installed.

### 1. Clone the repository

```bash
git clone https://github.com/subodhin/ai-systems-foundry.git
cd ai-systems-foundry
```

### 2. Install Tesseract OCR

Tesseract is a system program used for scanned PDF pages. `pytesseract` is the Python interface; installing the Python package alone does not install Tesseract.

```bash
sudo apt-get update
sudo apt-get install -y tesseract-ocr
```

### 3. Create and activate a Python virtual environment

Use Python 3.8.10, which is the project's validated Python version.

```bash
python3.8 -m venv .venv
source .venv/bin/activate
python --version
```

On Windows, create the environment with an installed Python 3.8 interpreter and activate it with `.venv\\Scripts\\activate` in Command Prompt or `.venv\\Scripts\\Activate.ps1` in PowerShell.

### 4. Install Python dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 5. Start Docker and Qdrant

Start Docker Desktop or the Docker service. If you already have a Qdrant container, start that container and check that it is running:

```bash
docker start <your-qdrant-container-name>
docker ps
```

Qdrant must be reachable at `http://localhost:6333` from the machine running Streamlit. Use your server's reachable URL in the Vector Database lab settings if it runs elsewhere. Keep using your existing Qdrant container and storage; this project does not create or manage another container. The lab only manages collections whose names start with `foundry_`.

### 6. Install and start Ollama

Install Ollama using its [official Linux instructions](https://ollama.com/download/linux). On Linux, the published install command is:

```bash
curl -fsSL https://ollama.com/install.sh | sh
```

Start Ollama using the method for your installation. Then download the embedding model required by the Embeddings and Vector Database labs:

```bash
ollama pull nomic-embed-text
ollama list
```

The default local API endpoint is `http://localhost:11434`.

### 7. Run the Streamlit app

```bash
streamlit run app.py
```

Open the local address printed by Streamlit. Select a lab from the sidebar. PDF extraction works without Ollama; embedding workflows need Ollama and the model above; the Vector Database lab also needs Qdrant.

## Prerequisites and Required Dependencies

`requirements.txt` is the source of truth for Python packages. Install the complete pinned environment with `python -m pip install -r requirements.txt`; do not install a separate Qdrant client version. The project pins `qdrant-client==1.12.1` for Python 3.8 compatibility.

| Dependency | Type | Purpose |
|---|---|---|
| Python 3.8.10 | Runtime | Runs the app and its pinned Python dependencies. |
| Streamlit (`streamlit==1.40.1`) | Python package | Provides the interactive browser UI and session state. |
| PyMuPDF (`PyMuPDF==1.24.11`) | Python package | Reads PDF metadata, extracts native text, and renders pages for OCR. |
| Tesseract OCR | System program | Recognizes text in scanned page images. Install separately from Python packages. |
| pytesseract (`pytesseract`) | Python package | Calls the installed Tesseract executable from Python. |
| Pillow (`pillow==10.4.0`) | Python package | Opens page images before OCR. |
| Ollama | External local service | Serves local embedding models through its HTTP API. |
| `nomic-embed-text` | Ollama model | Produces the text vectors used by the embedding and Qdrant labs. |
| `qdrant-client==1.12.1` | Python package | Connects to Qdrant with `QdrantClient(url=...)` and performs collection, point, filter, and search operations. |
| Qdrant Docker server | External service | Stores vectors and executes similarity search; the current environment targets server version 1.19.0. |
| NumPy (`numpy==1.24.4`) | Python package | Validates vectors and calculates embedding similarity and distance metrics. |
| `langchain-core==0.2.43`, `langchain-text-splitters==0.2.4` | Python packages | Present in the pinned requirements; the current page chunker is implemented directly in this repository. |
| pandas (`pandas==2.0.3`) | Python package | Supports tabular data in the LLM sampling lab. |

Git and an internet connection are needed for initial setup. The internet is also needed to download Ollama and the model. After setup, local PDF, OCR, embedding, and Qdrant workflows can run without sending document text to a hosted AI service; Ollama and Qdrant must be reachable locally or at the configured addresses.

## System Requirements

These are practical project estimates, not strict or benchmarked limits. CPU-only execution is possible. Local embedding and LLM inference can take longer without a GPU, and speed depends on the model and document size. Expensive hardware is not required to learn with the project.

| Category | Guidance |
|---|---|
| **Minimum Requirements** | 64-bit Ubuntu/Linux or another supported OS; 4-core CPU; 8 GB RAM; at least 10 GB free storage, with additional space for downloaded models and documents; internet access for initial setup and model downloads. |
| **Recommended Requirements** | 6–8 CPU cores; 16 GB RAM or more; SSD storage with 20 GB or more available; optional GPU for faster local model inference. |

The amount of storage used by Ollama models, Docker images, Qdrant data, and uploaded documents varies. Keep enough free space for the models and datasets you choose.

## Technology Stack

| Technology | Role |
|---|---|
| Python | Application and lab logic |
| Streamlit | Interactive web interface |
| PyMuPDF | PDF reading, metadata, and page rendering |
| Tesseract OCR, pytesseract, Pillow | Scanned-page OCR |
| Ollama and `nomic-embed-text` | Local text embeddings |
| NumPy | Vector validation and similarity metrics |
| Qdrant server and `qdrant-client` | Persistent vector storage and filtered similarity search |
| pandas | LLM sampling lab data presentation |
| pytest | Automated unit and integration-style tests |

## Project Structure

```text
ai-systems-foundry/
├── app.py
├── assets/
│   └── ai-systems-foundry-preview.gif
├── components/
│   ├── agentic_ai_lab/
│   ├── chunking_lab/
│   ├── embedding_lab/
│   │   ├── embedding_service.py
│   │   ├── similarity.py
│   │   └── ui.py
│   ├── llm_sampling_lab/
│   │   ├── sampling.py
│   │   └── ui.py
│   ├── rag_engineering/
│   │   ├── chunking/chunker.py
│   │   ├── ocr/ocr_engine.py
│   │   ├── pdf_ingestion/extractor.py
│   │   ├── pdf_ingestion/ui.py
│   │   └── text_cleaning/cleaner.py
│   ├── rag_lab/
│   ├── retrieval_lab/
│   ├── vector_database_lab/
│   │   ├── qdrant_service.py
│   │   └── ui.py
│   └── pdf_ingestion_lab.py
├── core/
├── tests/
├── README.md
├── README_local.md
├── pytest.ini
└── requirements.txt
```

The empty lab package directories are extension points. The implemented PDF, OCR, cleaning, chunking, embedding, Qdrant, and sampling code lives in the listed modules.

## Architecture and Data Flow

The current document and retrieval path is:

```text
PDF → Extraction/OCR → Cleaning → Chunking → Embeddings → Qdrant → Retrieval
```

1. **PDF:** PyMuPDF reads each page. Pages with enough native text use direct extraction; pages without enough text are rendered and passed to Tesseract OCR.
2. **Cleaning:** Unicode and whitespace are normalized while paragraph breaks and meaningful punctuation are retained.
3. **Chunking:** Each cleaned page is split independently. Chunks keep the document ID, page number, chunk index, character offsets, and extraction method.
4. **Embeddings:** Ollama embeds each chunk with `nomic-embed-text`. The collection dimension is taken from the returned vector.
5. **Qdrant:** Vectors and chunk metadata are inserted into a `foundry_` collection on the configured server.
6. **Retrieval:** The query is embedded with the same configured Ollama model. Qdrant returns Top-K chunks, optionally restricted by an exact metadata match.

Collection creation, listing, insertion, search, filtering, statistics, and deletion are implemented. The separate answer-generation and evaluation stages below the retrieval step are planned work:

```text
Retrieved context → Context construction → RAG answer generation → Evaluation
```

No answer generation or end-to-end RAG quality evaluation is currently claimed as complete.

## What We're Building / Roadmap

| Status | Work |
|---|---|
| **Implemented** | PDF native extraction and OCR; text cleaning; page-aware chunking; Ollama embeddings; vector metric experiments; Qdrant-backed vector storage, metadata filtering, and Top-K retrieval; LLM sampling controls. |
| **In progress** | Improving lab usability, setup guidance, validation, and test coverage as workflows are connected. |
| **Upcoming** | Dedicated retrieval experiments; hybrid search; reranking; context construction; RAG answer generation; retrieval and answer evaluation; security controls; observability. |
| **Exploration areas** | More agentic AI workflows and practical AI system experiments. |

Planned topics are not presented as implemented features. The roadmap can change as labs are developed and validated.

## Who Is This For?

- Beginners who want to see what each part of an AI workflow does.
- Developers learning document processing, embeddings, vector databases, or RAG.
- AI engineers who want a small, inspectable environment for trying component-level ideas.
- Educators and teams looking for practical demonstrations that run on local services.

## Contributing

Contributions are welcome. Start by opening an issue to describe a bug, documentation improvement, or lab idea. For a code change, fork the repository, create a focused branch, and keep the change aligned with the existing component structure.

Before opening a pull request, install the requirements, run the relevant tests and the full suite with `pytest`, and check formatting issues with `git diff --check`. If a workflow needs Ollama, Tesseract, or Qdrant, describe whether your verification used a mock or a live service. Do not include API keys, document contents, or local service data in issues or commits.

Pull requests should explain the change, how it was checked, and any remaining limitations. Small, focused changes make the labs easier to review and maintain.

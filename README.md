<div align="center">
  <img src="https://capsule-render.vercel.app/api?type=rect&color=0:172554,50:3730A3,100:6D28D9&height=120&section=header&text=AI%20Systems%20Foundry&fontSize=32&fontColor=FFFFFF&animation=fadeIn&fontAlignY=50&desc=Explore%20%7C%20Experiment%20%7C%20Build%20AI&descAlignY=75&descSize=13" width="100%" />

  <h3>Explore. Experiment. Build AI Systems.</h3>

  <p>
    An interactive playground for learning AI engineering by doing.
    <br/>
    Explore LLMs, document processing, embeddings, vector databases and RAG.
  </p>

  <p><i>Learn the concepts. Run the experiments. Understand how real AI systems work.</i></p>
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

---

## Project Overview

AI Systems Foundry is an open-source playground for exploring how modern AI systems work.

Instead of learning only through theory, you can experiment with real components through interactive Streamlit labs.

Explore how documents become searchable, how embeddings represent text, how vector databases retrieve information, and how LLM sampling affects output.

**The goal:** Make practical AI engineering easier to understand, experiment with and build.

## Explore the Labs

Learn one component at a time.

| Lab | What You'll Explore | Status |
|---|---|---|
| PDF Ingestion & OCR | Extract text from digital and scanned PDFs | Completed |
| Text Cleaning | Clean and normalize extracted text | Completed |
| Chunking | Split documents into meaningful, overlapping chunks | Completed |
| Embeddings | Generate text vectors and explore similarity metrics | Completed |
| Vector Database | Store vectors and experiment with Qdrant search and filters | Implemented |
| LLM Sampling | Experiment with Temperature, Top-K and Top-P | Completed |
| Retrieval | Explore retrieval strategies and ranking | Planned |
| RAG Generation | Generate answers using retrieved context | Planned |

### What can you experiment with?

**Embeddings**
- Generate embeddings using Ollama.
- Inspect vector dimensions and values.
- Compare cosine similarity, Euclidean distance, Manhattan distance and dot product.
- Explore vector normalization.

**Vector Database**
- Upload a handbook PDF.
- Process, chunk and embed its content.
- Store vectors in Qdrant.
- Run Top-K similarity searches.
- Explore metadata filtering and collection statistics.

**LLM Sampling**
- Experiment with Temperature, Top-K and Top-P.
- Understand how sampling parameters influence text generation.

*Note: The current sampling lab is an educational simulator, not a live LLM connection. Full RAG answer generation and evaluation are planned.*

## Getting Started

Get the playground running locally in a few steps.

### 1. Clone the repository

```bash
git clone https://github.com/subodhin/ai-systems-foundry.git
cd ai-systems-foundry
```

### 2. Install Tesseract OCR

Required for extracting text from scanned PDF pages.

```bash
sudo apt-get update
sudo apt-get install -y tesseract-ocr
```

### 3. Create a Python environment

Python 3.8.10 is the validated project version.

```bash
python3.8 -m venv .venv
source .venv/bin/activate
```

### 4. Install dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 5. Start Ollama

Install Ollama using its [official installation instructions](https://ollama.com/download/linux).

Download the embedding model:

```bash
ollama pull nomic-embed-text
```

### 6. Start Qdrant

The Vector Database lab requires a running Qdrant server.

If you already have a Qdrant container:

```bash
docker start <your-qdrant-container-name>
```

The default endpoint is:

```text
http://localhost:6333
```

The lab manages only collections with the `foundry_` prefix.

### 7. Launch AI Systems Foundry

```bash
streamlit run app.py
```

Open the local address displayed in your terminal and select a lab from the sidebar.

**You're ready to experiment!**

> You don't need every service to explore every lab. PDF ingestion and LLM sampling can be explored independently. Embeddings require Ollama; the Vector Database lab requires both Ollama and Qdrant.

## Prerequisites and Required Dependencies

| Dependency | Purpose |
|---|---|
| Python 3.8.10 | Application runtime |
| Streamlit 1.40.1 | Interactive interface |
| PyMuPDF 1.24.11 | PDF extraction and rendering |
| Tesseract OCR | Scanned document text extraction |
| pytesseract & Pillow | Python OCR integration |
| Ollama | Local embedding generation |
| nomic-embed-text | Embedding model |
| qdrant-client 1.12.1 | Qdrant integration |
| Qdrant Server | Vector storage and search |
| NumPy 1.24.4 | Vector calculations |
| pandas 2.0.3 | Sampling lab data |
| pytest | Automated testing |

Python dependencies are pinned in `requirements.txt`.

## System Requirements

The following are practical estimates, not strict hardware limits.

| | Minimum | Recommended |
|---|---|---|
| CPU | 4 cores | 6–8 cores |
| RAM | 8 GB | 16 GB or more |
| Storage | 10 GB free | 20 GB or more |
| GPU | Not required | Optional |

CPU-only execution is supported. Local model performance depends on available hardware and model size.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core application logic |
| Streamlit | Interactive labs |
| PyMuPDF & Tesseract | Document processing |
| Ollama | Local AI model integration |
| nomic-embed-text | Text embeddings |
| NumPy | Vector mathematics |
| Qdrant | Vector database |
| pandas | Data presentation |
| pytest | Testing |

## Project Structure

```text
ai-systems-foundry/
├── app.py
├── assets/
├── components/
│   ├── embedding_lab/
│   ├── llm_sampling_lab/
│   ├── rag_engineering/
│   │   ├── chunking/
│   │   ├── ocr/
│   │   ├── pdf_ingestion/
│   │   └── text_cleaning/
│   ├── vector_database_lab/
│   ├── retrieval_lab/
│   ├── rag_lab/
│   └── agentic_ai_lab/
├── core/
├── tests/
├── README.md
├── README_local.md
├── pytest.ini
└── requirements.txt
```

## Architecture and Data Flow

The current document processing and retrieval workflow:

```text
PDF Document
     |
     v
Text Extraction / OCR
     |
     v
Text Cleaning
     |
     v
Chunking
     |
     v
Embedding Generation
     |
     v
Qdrant Vector Database
     |
     v
Similarity Search / Retrieval
```

Each stage is implemented as a separate component so it can be explored and tested independently.

The next stages planned for the project are:

```text
Retrieved Context
     |
     v
Context Construction
     |
     v
LLM Generation
     |
     v
Answer Evaluation
```

## What We're Building / Roadmap

| Status | Focus |
|---|---|
| Completed | PDF processing, OCR, cleaning, chunking, embeddings and LLM sampling |
| Implemented | Qdrant vector storage, metadata filtering and Top-K retrieval |
| Upcoming | Hybrid search, reranking and context construction |
| Upcoming | RAG generation and evaluation |
| Exploration | Security, observability and agentic AI workflows |

The project will continue to grow through small, practical and independently testable labs.

## Who Is This For?

- **Beginners:** Understand AI concepts through hands-on experiments.
- **Developers:** Learn how to work with embeddings, vector databases and RAG.
- **AI Engineers:** Explore implementation details and practical engineering trade-offs.
- **Educators:** Demonstrate modern AI concepts using interactive tools.

## Contributing

Contributions, ideas and improvements are welcome.

1. Open an issue describing the improvement or feature.
2. Create a focused feature branch.
3. Implement and test your changes.
4. Run the test suite:

```bash
pytest
```

5. Check your changes:

```bash
git diff --check
```

Open a pull request describing your changes and how you tested them.

Let's make AI engineering easier to explore and understand.

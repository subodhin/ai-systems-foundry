<div align="center">
  <img src="https://capsule-render.vercel.app/api?type=rect&color=0:9370DB,100:5B21B6&height=110&section=header&text=AI%20Systems%20Foundry&fontSize=30&fontColor=FFFFFF&animation=fadeIn&fontAlignY=55" width="100%" />
  <br/>
  <b>Explore. Experiment. Learn AI by Doing.</b>
  <br/><br/>
  New to AI or exploring what's next in your tech journey?
  <br/>
  Learn, experiment, and discover AI concepts through hands-on labs.
</div>

---
An open-source, hands-on playground for learning how modern AI systems work - from LLM fundamentals and document processing to RAG, embeddings, vector databases and agentic AI.

Designed for beginners and intermediate learners. Learn at your own pace through practical experiments, interactive labs and lightweight tools.

---

## 📑 Table of Contents

1. [Explore the Labs](#-explore-the-labs)
2. [Getting Started](#-getting-started)
3. [System Requirements](#-system-requirements)
4. [Technology Stack](#-technology-stack)
5. [Project Structure](#-project-structure)
6. [What We're Building](#-what-were-building)
7. [Who Is This For?](#-who-is-this-for)
8. [Contribute](#-contribute)

---

## ◈ Explore the Labs

Pick a topic, experiment with it and understand how AI works.

| Lab | What You Can Explore | Status |
|---|---|---|
| PDF Ingestion | Extract text from digital, scanned and mixed PDFs using native extraction and OCR | Available |
| Text Processing | Clean and prepare text for AI applications | In Progress |
| Chunking | Explore document chunking strategies in the interactive PDF lab | Available |
| Embeddings | Generate text vectors and compare them with cosine similarity | Available |
| Vector Database | Explore vector storage and search | Coming Soon |
| Retrieval | Experiment with similarity search and retrieval | Coming Soon |
| RAG Generation | Generate answers using retrieved context | Coming Soon |
| LLM Sampling | Experiment with Temperature, Top-K and Top-P | Available |

*Labs are developed progressively.*

### Chunking in the RAG pipeline

After PDF extraction and text cleaning, chunking divides each page into
retrievable passages. Retrieval works with these focused passages instead of
searching one large document, and the passage metadata keeps each result tied
to its source page.

The chunking lab uses a recursive character-based strategy. It prefers
paragraph boundaries (`\n\n`), then line boundaries, sentence endings, spaces,
and finally a character limit when no natural boundary fits. Its defaults are
1,000 characters per chunk and 150 characters of overlap. Overlap repeats
nearby text across chunk boundaries to retain context; increasing it also
increases stored text and can produce duplicate retrieved context.

Each chunk records its `document_id`, one-based `page_number`, zero-based
`chunk_index`, half-open `start_char` and `end_char` offsets in the cleaned page
text, `extraction_method`, and chunk `text`.

To try it, launch the app, select **Chunking** (or **PDF Ingestion**), upload a
PDF, and choose **Generate chunks**. Adjust chunk size and overlap and generate
again to compare page distribution, chunk sizes, source coverage, and chunk
previews without uploading the PDF again in the same session.

### Embeddings Lab

The Embeddings Lab generates vectors from text with Ollama's HTTP `/api/embed`
endpoint, displays model, dynamically detected vector dimensions, latency and
a vector preview, and compares two texts with cosine similarity, cosine distance,
Euclidean (L2) distance, Manhattan (L1) distance, and dot product. It reports
each vector's L2 norm and unit-normalized status, with an optional experiment
comparing L2-normalized vectors.

Prerequisites: install and start [Ollama](https://ollama.com/) locally. Pull the
default model:

```bash
ollama pull nomic-embed-text
```

Run the playground with `streamlit run app.py`, then choose **Embeddings** in
the sidebar. The default endpoint is `http://localhost:11434`; the current
default model is `nomic-embed-text`. The lab reads vector dimensions from the
API response rather than assuming a fixed size. Cosine metrics compare
direction; Euclidean distance measures straight-line distance; Manhattan
distance sums coordinate-wise differences; dot product depends on both
direction and magnitude. L2 normalization sets vector length to one, making
dot product equal cosine similarity, while changing distance values. Raw
vectors remain available because embeddings are not assumed to be normalized.
Run `pytest` from the project root; Ollama calls are mocked.

Metric scores depend on the embedding model, input, and chosen metric. A high
similarity score does not guarantee relevance, and there is no universal
relevance threshold. This lab does not persist vectors or provide vector
database search.

---

## ⌘ Getting Started

You don't need a complex AI environment to get started.

### 1. Clone the repository

```bash
git clone https://github.com/subodhin/ai-systems-foundry.git
cd ai-systems-foundry
```

### 2. Create a virtual environment

```bash
python3 -m venv .venv
```

### 3. Activate the environment

**Linux / macOS**

```bash
source .venv/bin/activate
```

**Windows**

```bash
.venv\Scripts\activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Launch the playground

```bash
streamlit run app.py
```

Open the local URL displayed in your terminal and start exploring!

---

## 💻 System Requirements

The core playground is designed to run locally without expensive infrastructure or a dedicated GPU.

| Requirement | Recommendation |
|---|---|
| Operating System | Windows, Linux or macOS |
| Python | 3.8 or later |
| RAM | 4 GB minimum recommended |
| Storage | 1 GB free space recommended |
| Git | Required to clone the repository |
| Internet | Required for initial setup and dependency installation |
| GPU | Not required for the core playground |

### Optional tools for specific labs

Some experiments require additional tools:

| Tool | Used For |
|---|---|
| Tesseract OCR | Extracting text from scanned documents |
| Ollama | Running local LLMs and embedding models |
| Qdrant | Vector database experiments |
| Groq API | Cloud-based LLM inference |

You can start with the core playground and install additional tools as you explore individual labs.

---

## ⬡ Technology Stack

The project prioritizes lightweight, open-source and beginner-friendly technologies.

| Technology | Purpose |
|---|---|
| Python | Core programming |
| Streamlit | Interactive user interface |
| PyMuPDF | PDF text extraction |
| Tesseract OCR | Scanned document text extraction |
| Pillow | Image processing |
| LangChain | Document processing and AI workflows |
| Ollama | Local LLM and embedding experiments |
| Qdrant | Vector database |
| Groq | LLM inference |

**Learning philosophy:** Start small, run locally and understand each component before moving to more advanced AI systems.

---

## ⌗ Project Structure

```text
ai-systems-foundry/
│
├── app.py
├── components/
│   ├── rag_engineering/
│   │   ├── pdf_ingestion/
│   │   ├── text_cleaning/
│   │   └── ...
│   │
│   ├── llm_sampling_lab/
│   └── ...
│
├── core/
├── assets/
├── tests/
├── requirements.txt
└── README.md
```

---

## ⟁ What We're Building

- Interactive experiments for understanding AI concepts.
- Hands-on exploration of LLMs and model parameters.
- Document ingestion and processing pipelines.
- End-to-end Retrieval-Augmented Generation (RAG).
- Embeddings, vector databases and retrieval techniques.
- Practical introductions to AI agents and agentic workflows.
- Experiments with modern AI engineering tools and techniques.

---

## ◉ Who Is This For?

AI Systems Foundry is an open learning playground for anyone curious about AI.

- **Students and beginners** taking their first steps into AI.
- **Software engineers** exploring LLMs and modern AI technologies.
- **Intermediate developers** looking to understand practical AI engineering.
- **Experienced professionals** transitioning into AI engineering.
- **AI enthusiasts** who enjoy learning by experimenting.

No need to be an AI expert. Start with a topic that interests you and learn one concept at a time.

---

## ⌬ Contribute

AI Systems Foundry is an evolving open-source learning project.

Ideas, feedback, suggestions and contributions are welcome.

**Author:** Subodhi Nanayakkara  
**GitHub:** [@subodhin](https://github.com/subodhin)

---

**Curious about AI? Pick a lab and give it a try.**

*Start small. Experiment freely. Keep learning.* ⚗️

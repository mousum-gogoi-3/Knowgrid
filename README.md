# Knowgrid — Base V1.0

**A local-first Windows desktop personal AI knowledge assistant powered by hybrid Retrieval-Augmented Generation (RAG), local Qwen3 models, and persistent conversation history.**

Knowgrid lets users build a private knowledge library from their own documents and ask questions using a locally running AI pipeline.

## Release Status

**Base V1.0: CLOSED / FROZEN — 22 December 2026**

This release has completed implementation, independent auditing, and manual Windows visual acceptance.

- Automated regression suite: **215 passed, 1 intentionally deselected**
- Independent release audit: **PASS WITH MINOR ISSUES**
- No Critical, High, or Medium findings.
- Base V1.1 and QLoRA fine-tuning have not started.

## Features

- PDF, TXT, and DOCX document ingestion.
- Document extraction, chunking, replacement, and deletion.
- Persistent SQLite-backed conversation history.
- Hybrid retrieval combining vector and BM25 search.
- Reciprocal Rank Fusion (RRF) and Qwen3 reranking.
- Grounded RAG answer generation with numbered source citations.
- Streaming responses using Server-Sent Events (SSE).
- Stop/cancellation support and incomplete-response persistence.
- Copy answers, selectable text, and conversation management.
- Rebuildable ChromaDB and BM25 indexes.
- Resizable desktop workspace.
- Local model management with a single-active-model constraint.

## Architecture

| Component | Technology |
|---|---|
| Desktop UI | PySide6, Qt Quick, QML |
| Backend | FastAPI, Uvicorn |
| Desktop/backend communication | Localhost HTTP and SSE |
| Authoritative database | SQLite |
| Vector retrieval | ChromaDB |
| Keyword retrieval | BM25 |
| Rank fusion | Reciprocal Rank Fusion (RRF) |
| Reranking | Qwen3-Reranker-0.6B |
| Embeddings | Qwen3-Embedding-0.6B |
| Generation | Qwen3 8B |
| Local inference runtime | llama.cpp |
| Testing | pytest |

### RAG Pipeline

1. Documents are ingested and processed.
2. Text is divided into chunks.
3. Chunks are indexed in ChromaDB and BM25.
4. Vector and keyword retrieval each produce candidate results.
5. Reciprocal Rank Fusion combines the results.
6. Qwen3 reranks the candidates.
7. Relevant context is constructed for generation.
8. Qwen3 8B generates an answer with numbered source citations.

## Project Structure

```text
Knowgrid/
├── backend/             # FastAPI backend and RAG services
├── config/              # Settings and portable path management
├── desktop/             # PySide6 desktop application
│   └── qml/             # Qt Quick/QML interface
├── evaluation/
│   └── datasets/        # Evaluation datasets
├── prd/                 # PRDs, implementation reports and audits
├── tests/               # Automated regression tests
├── requirements.txt     # Pinned Python dependencies
├── Commands.txt         # Application launch command
└── README.md
```

Runtime databases, indexes, personal documents, local model weights, caches, and generated reports are intentionally excluded from version control.

## Requirements

- Windows 10/11, 64-bit.
- Python 3.12.10.
- NVIDIA GPU recommended for local model inference.
- llama.cpp Windows runtime.
- Qwen3 8B generation model.
- Qwen3 Embedding-0.6B GGUF.
- Qwen3 Reranker-0.6B GGUF.

The generation, embedding, and reranking models are not included in this repository. Users must obtain compatible model files separately.

## Setup

### 1. Clone the repository

```powershell
git clone <YOUR-REPOSITORY-URL>
cd Knowgrid
```

### 2. Create a Python virtual environment

```powershell
py -3.12 -m venv .venv
```

### 3. Activate the environment

```powershell
.\.venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 5. Configure local dependencies

Knowgrid stores local settings in:

```text
config/settings.json
```

This file stores machine-specific settings and is intentionally excluded from Git. Knowgrid uses default settings when the file is absent; local settings are saved to this file.

Configure the following paths according to your local installation:

- `llama_dir`: Directory containing the llama.cpp runtime.
- `generation_model_path`: Path to the Qwen3 8B GGUF model.
- `tesseract_path`: Optional Tesseract executable path.

The embedding and reranker model files must be placed in the local `models/` directory using their configured filenames.

### 6. Launch Knowgrid

```powershell
python -m desktop.main
```

Refer to the application's configuration and runtime requirements before starting inference.

## Storage and Privacy

Knowgrid is designed as a local-first application.

- SQLite is the authoritative database.
- ChromaDB and BM25 indexes are locally stored and rebuildable.
- Uploaded documents and processed artifacts remain on the local machine.
- Local model weights are not distributed through this repository.
- The backend communicates through localhost and uses a random per-launch authentication token.

The repository does not contain your personal knowledge library or production database.

## Known Limitations

The following limitations are accepted in Base V1.0:

1. Live answer verification is not wired into the RAG service. Answers may display an `Unverified` status.
2. The subprocess startup authentication/shutdown test remains excluded pending test isolation work.
3. Custom splitter dimensions persist only for the current application session.
4. A prefill-stop timing test has previously shown an occasional timing flake under heavy CPU load.

These are documented release limitations, not claims of completed functionality.

## Future Work

The following are outside the Base V1.0 release:

- Base V1.1 enhancements.
- QLoRA fine-tuning.
- Advanced answer verification.

Any future implementation requires separate design and approval.

## License

No license has been added yet. All rights are reserved by default unless a license is added to this repository.

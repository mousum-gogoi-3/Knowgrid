# Knowgrid — Setup Guide

**Version:** Base V1.0  
**Platform:** Windows 10/11 (64-bit)  
**Repository:** https://github.com/mousum-gogoi-3/Knowgrid  
**Application type:** Local-first desktop RAG application

---

## 1. Introduction

Knowgrid is a local-first personal AI knowledge assistant. It allows you to upload documents, search their contents, and ask questions using Retrieval-Augmented Generation (RAG).

The application uses:

- Python for application logic.
- PySide6 and QML for the desktop interface.
- FastAPI for the local backend.
- SQLite for application data.
- ChromaDB for vector search.
- BM25 for keyword search.
- Reciprocal Rank Fusion (RRF) for combining search results.
- Qwen3 models for embeddings, reranking, and answer generation.
- llama.cpp for local model inference.

**Important:** GitHub contains the application source code. It does not contain the AI model files, llama.cpp binaries, your documents, or runtime databases. These must be installed or downloaded separately.

## 2. System requirements

### Minimum recommended configuration

| Component | Requirement |
|---|---|
| Operating system | Windows 10/11, 64-bit |
| Python | Python 3.12 |
| RAM | 16 GB |
| Storage | SSD recommended |
| CPU | Modern 64-bit processor |
| GPU | NVIDIA GPU recommended |
| GPU VRAM | Approximately 8 GB recommended |
| Internet | Required for initial downloads |

CPU-only operation may be possible, but inference will generally be slower. Hardware requirements are targets, not guarantees of performance.

### Required software

Install the following:

1. Python 3.12.
2. Git for Windows.
3. llama.cpp for Windows.
4. The three required GGUF model files.

Download links:

- Python: https://www.python.org/downloads/
- Git: https://git-scm.com/downloads/win
- llama.cpp: https://github.com/ggml-org/llama.cpp/releases

During Python installation, enable **Add Python to PATH**.

After installation, open PowerShell and verify:

```powershell
py --version
git --version
```

Make sure Python 3.12 is available.

## 3. Download the Knowgrid source code

Open PowerShell.

Choose a location where you have enough free storage. For example, use the D drive:

```powershell
cd D:\
```

Clone the repository:

```powershell
git clone https://github.com/mousum-gogoi-3/Knowgrid.git
```

Enter the project directory:

```powershell
cd Knowgrid
```

Verify that the project files are present:

```powershell
Get-ChildItem
```

You should see folders such as:

- backend
- config
- desktop
- evaluation
- tests

You should also see:

- README.md
- requirements.txt
- Commands.txt
- .gitignore

## 4. Create the Python environment

Knowgrid uses a Python virtual environment to keep its dependencies separate from other Python projects.

Create the environment:

```powershell
py -3.12 -m venv .venv
```

Activate it:

```powershell
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation because of its execution policy, use this command for the current PowerShell session:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

Then activate again:

```powershell
.\.venv\Scripts\Activate.ps1
```

Upgrade pip:

```powershell
python -m pip install --upgrade pip
```

Install the project dependencies:

```powershell
pip install -r requirements.txt
```

Wait until installation completes.

Verify Python:

```powershell
python --version
```

Verify pip:

```powershell
pip --version
```

**Important:** Run future Knowgrid Python commands with the `.venv` environment activated.

## 5. Install llama.cpp

Knowgrid uses llama.cpp as its local inference runtime.

It is responsible for running the Qwen models.

### 5.1 Download llama.cpp

Open the official release page:

https://github.com/ggml-org/llama.cpp/releases

Download a compatible Windows x64 build.

Choose:

- CUDA build if you have a compatible NVIDIA GPU.
- CPU build if you do not have a supported GPU or want CPU-only inference.

For NVIDIA systems, check your GPU and driver:

```powershell
nvidia-smi
```

If this command works, it should display your NVIDIA GPU and driver information.

The CUDA version of the llama.cpp package must be compatible with your system and NVIDIA driver. Follow the release notes for the selected build.

### 5.2 Extract llama.cpp

For a simple setup, create:

```text
D:\llama
```

Extract the downloaded package into this folder.

The important executable is:

```text
D:\llama\llama-server.exe
```

Your own installation directory can be different. The path must match the path configured for Knowgrid.

For CUDA builds, keep the required DLL files from the downloaded package alongside the executable. Do not separate the executable from its runtime DLLs.

### 5.3 Verify llama.cpp

Open PowerShell:

```powershell
D:\llama\llama-server.exe --version
```

If your installation is in a different location, replace the path.

The command should print the llama.cpp version and build information.

**Compatibility note:** The Base V1.0 development environment was validated using llama.cpp `1.2.0-dev`, build `13368`. Model compatibility, particularly reranking, can depend on the llama.cpp build. Using an arbitrary older build may cause model-loading or inference problems.

## 6. Download the Qwen models

Knowgrid requires three models.

Each model has a separate responsibility:

| Model | Purpose |
|---|---|
| Qwen3 8B | Generates answers |
| Qwen3 Embedding 0.6B | Converts text into vectors |
| Qwen3 Reranker 0.6B | Reranks retrieved search results |

Create the model directory:

```powershell
New-Item -ItemType Directory -Force -Path .\models
```

The embedding and reranker models must be placed inside this directory.

The generation model can be stored in this directory or another accessible location. Its full file path must be configured using `generation_model_path` in `config/settings.json`.

### 6.1 Qwen3 8B — Generation model

Download the Q4_K_M GGUF version:

Model page:

https://huggingface.co/Qwen/Qwen3-8B-GGUF

Required file:

```text
Qwen3-8B-Q4_K_M.gguf
```

Direct download:

https://huggingface.co/Qwen/Qwen3-8B-GGUF/resolve/main/Qwen3-8B-Q4_K_M.gguf

The file is approximately 5 GB.

Save the downloaded file in a location of your choice.

You will configure its full path using `generation_model_path` in Section 7.

### 6.2 Qwen3 Embedding 0.6B

Download the Q8_0 GGUF version.

Official model page:

https://huggingface.co/Qwen/Qwen3-Embedding-0.6B-GGUF

Required file:

```text
Qwen3-Embedding-0.6B-Q8_0.gguf
```

The official model repository provides this quantization.

Save it inside:

```text
Knowgrid\models\
```

The file is approximately 640 MB.

### 6.3 Qwen3 Reranker 0.6B

Download the Q4_K_M GGUF version.

Model page:

https://huggingface.co/tensorblock/Qwen_Qwen3-Reranker-0.6B-GGUF

Required file:

```text
Qwen3-Reranker-0.6B-Q4_K_M.gguf
```

Save it inside:

```text
Knowgrid\models\
```

The file is approximately 400 MB.

Use the Q4_K_M file, not an arbitrary quantization or a different model architecture.

### 6.4 Verify the model directory

After downloading the embedding and reranker models, run:

```powershell
Get-ChildItem .\models
```

The directory should contain these two files:

```text
models/
    Qwen3-Embedding-0.6B-Q8_0.gguf
    Qwen3-Reranker-0.6B-Q4_K_M.gguf
```

The generation model may also be stored here, but this is optional. It can be stored elsewhere if its full path is configured in `generation_model_path`.

Check that the downloads completed fully. A partially downloaded GGUF file cannot be used reliably.

**Storage note:** The three model files together require roughly 6 GB of disk space. Keep additional free space for Python dependencies, application data, indexes, and uploaded documents.
## 7. Configure Knowgrid

Knowgrid stores local machine-specific configuration in:

```text
config\settings.json
```

This file is excluded from GitHub.

The configuration uses these settings:

| Setting | Purpose |
|---|---|
| `llama_dir` | Directory containing `llama-server.exe` |
| `generation_model_path` | Full path to the Qwen3 8B GGUF file |
| `embedding_model_file` | Embedding filename inside `models/` |
| `embedding_dim` | Embedding dimension; default 1024 |
| `reranker_model_file` | Reranker filename inside `models/` |
| `tesseract_path` | Optional Tesseract executable path |

Use paths appropriate for your computer.

For example:

```json
{
  "llama_dir": "D:/llama",
  "generation_model_path": "D:/Knowgrid/models/Qwen3-8B-Q4_K_M.gguf",
  "embedding_model_file": "Qwen3-Embedding-0.6B-Q8_0.gguf",
  "embedding_dim": 1024,
  "reranker_model_file": "Qwen3-Reranker-0.6B-Q4_K_M.gguf",
  "tesseract_path": ""
}
```

The generation model can be stored outside the Knowgrid directory. The embedding and reranker filenames refer to files inside `Knowgrid\models\`.

Do not add unsupported setting names. Refer to `config/settings.py` for the complete settings schema.

## 8. Launch Knowgrid

Make sure:

- You are inside the Knowgrid project directory.
- The Python virtual environment is activated.
- Dependencies have been installed.
- llama.cpp is installed.
- All three model files are downloaded.
- The local model and executable paths are configured.

Launch the desktop application:

```powershell
python -m desktop.main
```

Knowgrid should open its desktop interface.

The application manages its local backend and model lifecycle. You normally do not need to start a separate FastAPI server manually.

Model loading may take some time, depending on your computer and available memory.

## 9. First-time application usage

Once Knowgrid opens:

### Step 1 — Open the Source Library

Navigate to the Source Library section.

### Step 2 — Upload a document

The supported document formats are:

- PDF
- TXT
- DOCX

### Step 3 — Wait for ingestion

Knowgrid processes the uploaded document.

Its ingestion pipeline includes:

1. File validation.
2. Text extraction.
3. Document chunking.
4. Embedding generation.
5. Vector indexing.
6. BM25 indexing.
7. Metadata persistence.

Wait for ingestion to finish before asking questions about the document.

### Step 4 — Ask a question

Open the chat interface and ask a question about the uploaded document.

Knowgrid uses hybrid retrieval:

1. Vector search.
2. BM25 keyword search.
3. Reciprocal Rank Fusion.
4. Reranking.
5. Qwen3 answer generation.
6. Citation and verification handling.

### Step 5 — Review the answer

Check the answer and its citations.

Remember that an answer marked Unverified has not passed the application's evidence verification process. Do not treat every generated answer as independently verified.

## 10. Where Knowgrid stores its data

Knowgrid is designed as a local-first application.

Its runtime data is stored within the project directory.

Important directories include:

| Directory | Purpose |
|---|---|
| `database/` | SQLite application database and backups |
| `data/source_library/` | Original uploaded documents |
| `data/processed/` | Extracted text and processed chunks |
| `indexes/chroma/` | ChromaDB vector index |
| `indexes/bm25/` | BM25 retrieval index |
| `models/` | Local GGUF models |
| `logs/` | Application logs |
| `config/` | Local application configuration |

These directories may be created or populated as the application runs.

Do not manually delete the database or index directories while Knowgrid is running. Doing so can cause data loss or index inconsistency.

## 11. Resource and performance considerations

Knowgrid runs local AI models, so performance depends heavily on system resources.

Recommended:

- 16 GB or more system RAM.
- An NVIDIA GPU with approximately 8 GB VRAM for accelerated inference.
- SSD storage.
- Sufficient free disk space for models and document indexes.

The Qwen3 8B generation model is the largest of the three models.

If your GPU has limited VRAM, inference may need to use CPU resources or partial GPU offloading, depending on the available llama.cpp build and application configuration.

Do not assume that all three models will remain loaded in GPU memory simultaneously. Knowgrid manages model execution according to its runtime design.

CPU-only systems may work more slowly.

## 12. Troubleshooting

### Problem 1 — Python is not recognized

Check:

```powershell
py --version
```

If Python is not found, install Python 3.12 and enable its PATH option.

### Problem 2 — Virtual environment activation fails

Run:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

Then:

```powershell
.\.venv\Scripts\Activate.ps1
```

### Problem 3 — Missing Python packages

Activate the virtual environment and run:

```powershell
pip install -r requirements.txt
```

### Problem 4 — llama-server.exe not found

Check that the executable exists:

```powershell
Test-Path "D:\llama\llama-server.exe"
```

If the result is `False`, correct the executable path in the local Knowgrid configuration.

### Problem 5 — Model file not found

Check the model directory:

```powershell
Get-ChildItem .\models
```

Verify that the configured model paths match the actual filenames and locations.

### Problem 6 — CUDA or GPU-related errors

Check:

```powershell
nvidia-smi
```

Verify that you downloaded the correct CUDA build of llama.cpp and retained its required DLL files.

If GPU acceleration is unavailable, use a compatible CPU build where supported.

### Problem 7 — Application fails to start

Check:

1. Python virtual environment activation.
2. Dependency installation.
3. Local settings and model paths.
4. llama.cpp executable availability.
5. Application logs.

If the issue continues, report the complete error message rather than changing random settings.

### Problem 8 — Answers are slow

Possible causes include:

- Limited RAM.
- Limited GPU VRAM.
- CPU-only inference.
- Other applications consuming GPU memory.
- First-time model loading.

Close unnecessary applications and check available system resources.

## 13. Updating Knowgrid

If you want to download newer source code later, first close Knowgrid.

Then open PowerShell inside the project directory:

```powershell
git pull
```

If you have made local code changes, commit or back them up before pulling.

After an update, review any release notes or dependency changes before launching the application.

Do not delete your database, source documents, or indexes just to update the source code.

## 14. Privacy and local operation

Knowgrid is designed for local-first usage.

Your uploaded documents, database, and indexes are stored locally within the application environment.

However:

- Initial software and model downloads require internet access.
- Your computer must have sufficient resources to run the models.
- Local operation does not automatically mean that every external component or dependency is free from network activity.
- Keep your model downloads and dependencies from trusted sources.

Do not upload confidential documents to a public repository.

## 15. Current release status

Knowgrid Base V1.0 was closed and frozen on 22 December 2026.

Release validation recorded:

- 215 tests passed.
- 1 test intentionally deselected.
- Independent final audit: PASS WITH MINOR ISSUES.
- No Critical, High, or Medium findings remained.

Some accepted limitations remain, including cases where evidence verification may be unavailable and answers can be marked Unverified.

This is a source-code release, not a packaged Windows installer. Users must install the dependencies and models themselves.

## 16. Useful links

| Resource | Link |
|---|---|
| Knowgrid repository | https://github.com/mousum-gogoi-3/Knowgrid |
| Python | https://www.python.org/downloads/ |
| Git for Windows | https://git-scm.com/downloads/win |
| llama.cpp releases | https://github.com/ggml-org/llama.cpp/releases |
| Qwen3 8B GGUF | https://huggingface.co/Qwen/Qwen3-8B-GGUF |
| Qwen3 Embedding GGUF | https://huggingface.co/Qwen/Qwen3-Embedding-0.6B-GGUF |
| Qwen3 Reranker GGUF | https://huggingface.co/tensorblock/Qwen_Qwen3-Reranker-0.6B-GGUF |

---

**Knowgrid — Your personal knowledge, connected.**
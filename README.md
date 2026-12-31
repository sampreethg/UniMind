# DocAnchor

**Local-first, citation-grounded Retrieval-Augmented Generation (RAG) assistant for academic regulations, syllabi, and institutional policy documents.**

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/UI-Streamlit%20%E2%89%A51.35-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![FAISS](https://img.shields.io/badge/vector%20index-FAISS%20IndexIDMap2-0467DF?style=flat-square)](https://github.com/facebookresearch/faiss)
[![Inference](https://img.shields.io/badge/inference-Ollama%20(Local)-000000?style=flat-square)](https://ollama.com/)
[![License: AGPL v3](https://img.shields.io/badge/license-AGPLv3-blue?style=flat-square)](LICENSE)

DocAnchor ingests institutional documents (`.pdf`, `.docx`, `.txt`), indexes dense semantic embeddings alongside relational metadata, and answers user queries strictly from retrieved passages with inline `[Filename, Page X]` citations. All document parsing, embedding generation, vector search, and LLM inference execute locally with no third-party LLM API keys or outbound document transmission.

---

## Table of Contents

- [Core Capabilities](#core-capabilities)
- [Architecture](#architecture)
- [Repository Layout](#repository-layout)
- [Prerequisites](#prerequisites)
- [Quick Start](#quick-start)
- [Run with Docker](#run-with-docker)
- [Configuration](#configuration)
- [Verification & Sample Walkthrough](#verification--sample-walkthrough)
- [Testing](#testing)
- [Design & Implementation Notes](#design--implementation-notes)
- [Security & Privacy Posture](#security--privacy-posture)
- [Optional: Remote Demo via Cloudflare Tunnel](#optional-remote-demo-via-cloudflare-tunnel)
- [Known Limitations & Trade-offs](#known-limitations--trade-offs)
- [Troubleshooting](#troubleshooting)
- [Roadmap](#roadmap)
- [License](#license)

---

## Core Capabilities

- **Grounded, Citation-Enforced Synthesis:** Streams answers through Ollama (`qwen2.5-coder:7b` by default) via the OpenAI-compatible SDK with `temperature=0.0`, requiring inline `[Filename, Page X]` citations and explicit abstention when context does not support an answer.
- **Dual-Store Indexing (FAISS + SQLite):** Maps 384-dimensional L2-normalized `all-MiniLM-L6-v2` vectors in `faiss.IndexIDMap2(IndexFlatIP)` 1:1 with SQLite chunk records using collision-free monotonic IDs (`COALESCE(MAX(id), -1) + 1`).
- **Lifecycle-Safe Document Management:** Supports batch upload, idempotent re-upload (evicts prior chunks and vectors before re-indexing), synchronized deletion across SQLite and FAISS, and a modal chunk inspector with parsed `.txt` export.
- **Boundary-Aware Chunking:** Sliding-window character chunker (`chunk_size=1500`, `overlap=200`) that snaps splits to newline or space boundaries and guards against non-advancing overlap loops.
- **Retrieval Telemetry & Auditability:** Displays end-to-end latency, scanned passage count, cosine-similarity confidence badges (green at `>= 60%`, amber below `60%`), expandable source excerpts, and one-click Markdown transcript export.
- **Resilient Error Handling:** Surfaces actionable messages for unreachable Ollama instances, missing models, encrypted PDFs, zero-byte uploads, unsupported formats, and textless/scanned documents.

---

## Architecture

DocAnchor splits into two decoupled flows sharing a local dual store (`faiss_index.bin` + `documents.db`):

```mermaid
flowchart TB
    subgraph UI["Streamlit Interface (app.py)"]
        Upload["Document Upload & Management"]
        Chat["Chat Input & Suggested Chips"]
        Output["Streaming Answer, Citation Cards & Export"]
    end

    subgraph Ingest["Ingestion Pipeline"]
        Parse["parse_document (ingestion.py)"]
        Chunk["process_extracted_pages (chunking.py)"]
    end

    subgraph Retrieval["Embedding & Dual-Store Layer"]
        Embed["SentenceTransformer all-MiniLM-L6-v2 (CPU)"]
        FAISS["FAISS IndexIDMap2 / IndexFlatIP (faiss_index.bin)"]
        SQLite["SQLite Metadata Store (documents.db)"]
    end

    subgraph Gen["Generation Layer"]
        Prompt["Grounded Prompt Builder (llm.py)"]
        Ollama["Ollama OpenAI-Compatible API (/v1)"]
    end

    Upload --> Parse --> Chunk --> Embed
    Embed -->|"float32 L2-normalized vectors + int64 IDs"| FAISS
    Chunk -->|"documents + chunks rows"| SQLite

    Chat --> Embed
    Embed -->|"top_k=3 inner-product search"| FAISS
    FAISS -->|"ranked chunk IDs + cosine scores"| SQLite
    SQLite -->|"chunk text + filename + page_number"| Prompt
    Prompt -->|"temperature=0.0, stream=True"| Ollama
    Ollama --> Output
    SQLite -.->|"document inspector & delete sync"| Upload
```

### Data Model (`database.py`)

| Table | Column | Type / Constraint | Purpose |
| --- | --- | --- | --- |
| `documents` | `id` | `INTEGER PRIMARY KEY AUTOINCREMENT` | Internal document identifier |
| `documents` | `filename` | `TEXT UNIQUE` | Uploaded filename (deduplication key) |
| `documents` | `upload_timestamp` | `DATETIME DEFAULT CURRENT_TIMESTAMP` | Ingestion timestamp (used for sidebar ordering) |
| `chunks` | `id` | `INTEGER PRIMARY KEY` | Shared 1:1 ID with FAISS `IndexIDMap2` |
| `chunks` | `doc_id` | `INTEGER REFERENCES documents(id) ON DELETE CASCADE` | Parent document reference |
| `chunks` | `filename` | `TEXT` | Source filename for citation rendering |
| `chunks` | `page_number` | `INTEGER` | 1-indexed page number (`1` for DOCX/TXT) |
| `chunks` | `chunk_index` | `INTEGER` | Sequential chunk position within document |
| `chunks` | `text_content` | `TEXT` | Extracted chunk text |

### End-to-End Request Lifecycle

1. **Ingestion:** `parse_document()` extracts text per page (PDF) or full document (DOCX paragraphs + deduplicated table rows, TXT/MD/CSV with UTF-8 → Latin-1 fallback).
2. **Chunking:** `process_extracted_pages()` segments text into overlapping 1,500-character chunks (200-character overlap) while preserving `filename`, `page_number`, and `chunk_index`.
3. **Indexing:** `VectorStore.add_documents()` removes any existing record for the same `filename`, allocates collision-free IDs from SQLite, encodes normalized vectors on CPU, writes them to FAISS (`faiss_index.bin`), and persists metadata in SQLite. Failures trigger cleanup via `delete_document()`.
4. **Retrieval:** `VectorStore.search(query, top_k=3)` encodes the query, retrieves the highest inner-product matches (equivalent to cosine similarity for L2-normalized vectors), fetches chunk text from SQLite, clamps similarity scores to `[0.0, 100.0]%`, and preserves rank order.
5. **Generation:** `stream_grounded_answer()` formats retrieved passages with `[Source: <filename>, Page <page_number>]` headers and streams tokens from Ollama with `timeout=60.0` and `temperature=0.0`.

---

## Repository Layout

```text
university_rag_assistant/
├── app.py                   # Streamlit UI, session state, modals, telemetry, transcript export
├── ingestion.py             # File parsers (PDF via PyMuPDF, DOCX via python-docx, TXT/MD/CSV)
├── chunking.py              # Boundary-aware sliding-window text chunker
├── vector_store.py          # Embedding model wrapper, FAISS IndexIDMap2 lifecycle, rank search
├── database.py              # SQLite schema, CRUD operations, monotonic ID allocation
├── llm.py                   # Grounded prompt template and streaming Ollama OpenAI SDK client
├── test_rag.py              # Pytest unit and integration suite (9 tests)
├── sample_regulations.txt   # Sample institutional regulation corpus for quick verification
├── requirements.txt         # Python dependency constraints (pins numpy<2.0.0 for FAISS)
├── Dockerfile               # Lean CPU-only Python 3.11 container image (non-root)
├── docker-compose.yml       # Full-stack Compose setup (Ollama + DocAnchor + persistent volumes)
├── .dockerignore            # Keeps build context minimal and excludes local state/secrets
├── .streamlit/
│   └── config.toml          # Headless server config (port 8501; see Security note)
└── .gitignore               # Excludes venvs, bytecode, local DB/FAISS binaries, secrets, logs
```

Runtime artifacts created locally and excluded from Git:

- `documents.db` (or path set by `DATABASE_PATH`) — SQLite document and chunk metadata store
- `faiss_index.bin` — persisted FAISS `IndexIDMap2` vector index

---

## Prerequisites

- **Python 3.10+** (verified on Python 3.12.0)
- **[Ollama](https://ollama.com/)** installed locally
- **Model weights:** pull the default LLM (or configure `OLLAMA_MODEL` to any locally pulled model):
  ```bash
  ollama pull qwen2.5-coder:7b
  ```
- **First-run network access (one time):** `sentence-transformers` downloads `all-MiniLM-L6-v2` (~90 MB) into the local Hugging Face cache on initial startup. Subsequent runs operate without downloading model weights.

---

## Quick Start

### 1. Clone and install dependencies

**Windows (PowerShell):**

```powershell
git clone https://github.com/sampreethg/-Intelligent-University-Knowledge-Assistant.git
cd -Intelligent-University-Knowledge-Assistant

python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**macOS / Linux (bash/zsh):**

```bash
git clone https://github.com/sampreethg/-Intelligent-University-Knowledge-Assistant.git
cd -Intelligent-University-Knowledge-Assistant

python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 2. Start the Ollama server

In Terminal 1:

```bash
ollama serve
```

Verify the model is available locally:

```bash
ollama list
```

### 3. Launch the Streamlit application

In Terminal 2 (with the virtual environment activated):

```bash
python -m streamlit run app.py
```

By default, the app listens on `http://localhost:8501` using `.streamlit/config.toml`.

---

## Run with Docker

The repository includes a [`Dockerfile`](Dockerfile), [`.dockerignore`](.dockerignore), and [`docker-compose.yml`](docker-compose.yml) so DocAnchor runs consistently on Windows, macOS, and Linux.

### Option A: Full Stack with Docker Compose (Recommended)

Starts both **Ollama** and **DocAnchor** with persistent named volumes for models, SQLite/FAISS data (`/app/data`), and the Hugging Face embedding cache:

```bash
docker compose up --build -d
```

Pull the LLM once inside the Ollama container:

```bash
docker compose exec ollama ollama pull qwen2.5-coder:7b
```

Open `http://localhost:8501`.

To stop the stack while keeping indexed documents and downloaded models:

```bash
docker compose down
```

### Option B: DocAnchor Container Only (Using Host Ollama)

If Ollama is already running on your host machine:

```bash
docker build -t unimind .
docker run --rm -p 8501:8501 \
  -e OLLAMA_BASE_URL=http://host.docker.internal:11434/v1 \
  -e OLLAMA_MODEL=qwen2.5-coder:7b \
  -v unimind_data:/app/data \
  -v hf_cache:/app/.cache/huggingface \
  --add-host=host.docker.internal:host-gateway \
  unimind
```

> **Note:** `Dockerfile` installs CPU-only PyTorch wheels to keep the image lean and runs as a non-root user (`appuser`).

---

## Configuration

All runtime environment variables are optional and fall back to local defaults:

| Variable | Default | Defined In | Description |
| --- | --- | --- | --- |
| `OLLAMA_BASE_URL` | `http://localhost:11434/v1` | `llm.py` | Base URL for an OpenAI-compatible Ollama endpoint |
| `OLLAMA_MODEL` | `qwen2.5-coder:7b` | `llm.py` | Model tag served by Ollama |
| `DATABASE_PATH` | `documents.db` | `database.py` | Filesystem path for the SQLite metadata database |
| `FAISS_INDEX_PATH` | `faiss_index.bin` | `vector_store.py` | Filesystem path for the persisted FAISS index |

Example override in PowerShell:

```powershell
$env:OLLAMA_MODEL = "llama3.1:8b"
$env:DATABASE_PATH = ".\data\campus.db"
python -m streamlit run app.py
```

Example override in bash/zsh:

```bash
export OLLAMA_MODEL="llama3.1:8b"
export DATABASE_PATH="./data/campus.db"
python -m streamlit run app.py
```

Streamlit server defaults live in [`.streamlit/config.toml`](.streamlit/config.toml):

```toml
[server]
headless = true
enableCORS = false
enableXsrfProtection = false
port = 8501
```

> **Note:** `EMBEDDING_MODEL_NAME` (`all-MiniLM-L6-v2`), `chunk_size=1500`, `overlap=200`, `top_k=3`, and `timeout=60.0` are currently defined as module/call-site constants rather than environment variables.

---

## Verification & Sample Walkthrough

Use the included [`sample_regulations.txt`](sample_regulations.txt) to validate the full ingestion, retrieval, citation, and export pipeline:

1. Open the app at `http://localhost:8501` and dismiss the welcome dialog.
2. In the **Knowledge Hub** sidebar, upload `sample_regulations.txt` and click **Process & Index**.
3. Confirm sidebar metrics update to **Files: 1** and **Chunks: 3** (click the eye icon next to the file to inspect the stored segments).
4. Click each suggested inquiry chip and verify the grounded response matches the document:
   - **Minimum Attendance Rules:** expects 75% aggregate attendance, condonation down to 65% with medical records within 5 working days, and detention below 65%.
   - **Passing & Grading Policy:** expects 45% minimum in the end-semester exam and 50% cumulative aggregate (CIA 40% + End Semester 60%).
   - **Library Limits & Fines:** expects 4 books / 14 days for undergraduates, 5 INR/day for the first overdue week, escalating to 10 INR/day thereafter.
5. Ask an out-of-scope question (e.g., *"What is the hostel mess fee for 2026?"*) and confirm the assistant abstains rather than fabricating an answer.
6. Expand **Verified Institutional Citations** to check confidence scores and excerpts, then test **Export Answer & Sources (.md)**.

---

## Testing

Run the test suite from the repository root:

```bash
pytest -v
```

`test_rag.py` contains **9 unit and integration tests** executed against isolated temporary SQLite databases and FAISS indexes (`tmp_path` + `monkeypatch`):

| Test | What It Verifies |
| --- | --- |
| `test_split_text_with_overlap` | Multi-chunk splitting behavior and size bounds |
| `test_split_text_edge_cases` | Empty/whitespace input, short text, large overlap, and `overlap >= chunk_size` clamping |
| `test_process_extracted_pages` | Page metadata propagation, empty-page skipping, sequential `chunk_index` |
| `test_txt_parser` | Plain-text parsing and page numbering defaults |
| `test_ingestion_latin1_fallback` | Automatic UTF-8 → Latin-1 decoding fallback |
| `test_ingestion_empty_and_invalid` | `ValueError` enforcement for empty buffers and unsupported extensions |
| `test_database_crud` | Schema init, monotonic ID allocation, insert/retrieve/preview/list/delete lifecycle |
| `test_vector_store_workflow_and_collision_prevention` | End-to-end embedding, delete-then-insert ID collision prevention, ranked similarity search, and re-upload replacement |
| `test_llm_edge_cases` | Empty query and empty context guardrails without calling Ollama |

Last verified run: **`9 passed in 54.54s`** on Python 3.12.0 (`pytest 9.1.1`). The runtime is dominated by loading `all-MiniLM-L6-v2` on CPU during the vector store integration test; automated tests do not require a running Ollama daemon.

---

## Design & Implementation Notes

- **Supported Formats (Parser vs. UI):** `ingestion.py` supports `.pdf`, `.docx`, `.txt`, `.md`, and `.csv`. The Streamlit file uploader in `app.py` currently filters to `["pdf", "docx", "txt"]` — enabling `.md` and `.csv` in the UI only requires adding them to `type=[...]` in `app.py`.
- **DOCX Table Handling:** Tables are extracted row by row and joined with `" | "`, deduplicating consecutive identical cell values produced by horizontally merged cells in `python-docx`.
- **ID Collision Prevention:** Deleting chunks from FAISS removes their IDs from the index without shifting existing IDs. Instead of deriving new IDs from `index.ntotal` (which collides after deletions), `database.get_next_chunk_id()` queries `COALESCE(MAX(id), -1) + 1` in SQLite.
- **Cosine Similarity via Inner Product:** Embeddings are L2-normalized at encode time (`normalize_embeddings=True`), so `faiss.IndexFlatIP` inner products equal cosine similarity in `[-1, 1]`, which are clamped to `[0.0, 100.0]%` for badge display.
- **NumPy Pin (`numpy<2.0.0`):** Constrained in `requirements.txt` for compatibility with PyTorch, `sentence-transformers`, and `faiss-cpu` binary wheels.

---

## Security & Privacy Posture

- **Local Document Processing:** Uploaded files, chunk text, embeddings, and chat prompts stay on the host machine and are never transmitted to external LLM APIs.
- **No Application-Layer Auth:** DocAnchor does not include user authentication, RBAC, or multi-tenant isolation. Do not expose port `8501` directly to untrusted networks.
- **Streamlit Server Flags:** `.streamlit/config.toml` sets `enableCORS = false` and `enableXsrfProtection = false` to support headless/tunneled demos. Re-enable XSRF protection and place the app behind an authenticated reverse proxy before any shared or institutional deployment.
- **First-Run External Requests:** Beyond downloading `all-MiniLM-L6-v2` (on first startup) and Ollama weights (`ollama pull`), the UI stylesheet imports `Plus Jakarta Sans` from Google Fonts in the browser; in strictly air-gapped environments, the browser cleanly falls back to system sans-serif fonts.
- **Git Hygiene:** Local stores (`documents.db`, `faiss_index.bin`), `.streamlit/secrets.toml`, tunnel binaries, and logs are excluded via `.gitignore`.

---

## Optional: Remote Demo via Cloudflare Tunnel

For temporary, read-only evaluator sharing without opening firewall ports:

```bash
cloudflared tunnel --url http://localhost:8501
```

Cloudflare Quick Tunnels issue an ephemeral `https://*.trycloudflare.com` URL that expires when the `cloudflared` process terminates. Do not use unauthenticated quick tunnels for confidential or regulated institutional documents.

---

## Known Limitations & Trade-offs

- **No OCR:** Scanned or image-only PDFs raise a `ValueError` indicating no extractable text was found.
- **Dense-Only Retrieval:** Retrieval relies solely on `all-MiniLM-L6-v2` bi-encoder similarity (`top_k=3`). Exact policy codes, acronyms, and rare numerical identifiers may benefit from hybrid BM25 + dense retrieval and cross-encoder reranking.
- **Single-Page Attribution for Non-PDFs:** `.docx`, `.txt`, `.md`, and `.csv` documents are stored under `page_number = 1` because Word/text streams do not encode fixed print pagination.
- **No Cross-Store ACID Transactions:** `add_documents()` persists `faiss_index.bin` before inserting SQLite rows, and `delete_document()` removes SQLite rows before updating FAISS. While failures in `add_documents()` attempt rollback via `delete_document()`, a hard process crash mid-write can desynchronize the two files.
- **Single-Process Storage:** SQLite file locking and in-memory FAISS index persistence target single-instance local usage rather than concurrent multi-worker deployments.
- **CPU-Bound Defaults & LLM Latency:** Both embeddings (`device="cpu"`) and typical local Ollama setups run on CPU; long contexts or slow hardware may hit the 60-second OpenAI client timeout in `llm.py`.
- **LLM Grounding Is Probabilistic:** `temperature=0.0` and strict system prompts substantially reduce fabrication, but cannot mathematically guarantee zero unsupported claims across every model and query. Always verify critical decisions against the cited excerpts.

---

## Troubleshooting

| Symptom | Likely Cause | Fix |
| --- | --- | --- |
| `Unable to reach the local Ollama engine` | Ollama daemon is not running or `OLLAMA_BASE_URL` is unreachable | Start `ollama serve` and verify `OLLAMA_BASE_URL` (default `http://localhost:11434/v1`). |
| `The specified model '...' was not found` | Model tag has not been pulled locally | Run `ollama pull <model>` matching `OLLAMA_MODEL` (default `qwen2.5-coder:7b`). |
| Request times out after 60s | Slow CPU inference or large context window | Use a smaller/quantized Ollama model (e.g., 3B–4B class), enable GPU offloading in Ollama, or increase `timeout` in `llm.py`. |
| `No extractable text found ... Scanned images require OCR` | PDF contains rasterized page images rather than embedded text | Pre-process the PDF with an OCR tool (e.g., `ocrmypdf` or Tesseract) before uploading. |
| `PDF '...' is password protected` | Document is encrypted | Decrypt the PDF prior to ingestion. |
| `faiss_index.bin` and `documents.db` out of sync | Interrupted write or manual file removal | Remove both `faiss_index.bin` and `documents.db`, restart the app, and re-index source documents. |
| NumPy / FAISS import errors | NumPy 2.x installed in environment | Reinstall inside a fresh virtual environment using `pip install -r requirements.txt` (enforces `numpy<2.0.0`). |

---

## Roadmap

Potential next steps for taking DocAnchor toward multi-user institutional production:

- Hybrid retrieval (BM25 + dense FAISS via Reciprocal Rank Fusion) with optional cross-encoder reranking
- Configurable environment variables for `FAISS_INDEX_PATH`, embedding model, `top_k`, chunk parameters, and LLM timeout
- Expose `.md` and `.csv` in the Streamlit uploader to match `ingestion.py` parser support
- OCR fallback pipeline for scanned PDFs
- Automated retrieval evaluation harness (recall@k, MRR, citation-grounding checks) alongside `test_rag.py`
- Structured logging, persistent chat history, and authentication layer for shared deployments

---

## License

Licensed under the [GNU Affero General Public License v3.0 (AGPLv3)](LICENSE). Any distributed or network-hosted modified version of DocAnchor must make its corresponding source code available under the same license.

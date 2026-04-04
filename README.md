# 🔥 DocuMind AI — SME Knowledge Agent

> An offline, privacy-first RAG (Retrieval-Augmented Generation) system that lets small and medium businesses query their own documents — policies, quotations, emails, and spreadsheets — using local LLMs. No cloud. No data leaks. No subscriptions.

---

## Table of Contents

- [Overview](#overview)
- [Key Features](#key-features)
- [Architecture](#architecture)
- [Tech Stack](#tech-stack)
- [Project Structure](#project-structure)
- [Prerequisites](#prerequisites)
- [Installation](#installation)
- [Running the App](#running-the-app)
- [How to Use](#how-to-use)
- [Pipeline Deep Dive](#pipeline-deep-dive)
  - [1. Document Ingestion & Parsing](#1-document-ingestion--parsing)
  - [2. Embedding & Vector Storage](#2-embedding--vector-storage)
  - [3. Retrieval Strategy](#3-retrieval-strategy)
  - [4. Conflict Detection](#4-conflict-detection)
  - [5. Answer Generation](#5-answer-generation)
  - [6. CRM Ticket Integration](#6-crm-ticket-integration)
- [API Reference](#api-reference)
- [Configuration](#configuration)
- [Supported File Formats](#supported-file-formats)
- [Design Decisions](#design-decisions)
- [Known Limitations](#known-limitations)
- [Roadmap](#roadmap)
- [Contributing](#contributing)
- [License](#license)

---

## Overview

DocuMind AI is a **fully local, open-source knowledge agent** built for small businesses that deal with a high volume of internal documents — supplier quotations, policy PDFs, customer emails, and Excel pricing sheets. Instead of manually searching through files or relying on employee memory, DocuMind lets anyone ask plain-English questions and get cited, source-grounded answers in seconds.

The entire system runs on your machine using [Ollama](https://ollama.com/) for inference — your documents never leave your network.

The original prototype used Streamlit for the UI. This version decouples the backend into a clean **Flask REST API** and serves a **self-contained `index.html`** frontend with no build toolchain required.

---

## Key Features

- **Multi-format ingestion** — Upload PDF, Excel (`.xlsx`/`.xls`), email (`.eml`), and plain text files in one batch.
- **100% local inference** — Embedding and LLM calls go through Ollama; nothing is sent to external APIs.
- **Source-cited answers** — Every factual claim in the answer is tagged with the filename and section it came from.
- **Automatic conflict detection** — When two documents contradict each other on the same business rule (e.g., two different return policies with different day counts), the system flags it and automatically resolves the winner by document date.
- **Guaranteed source coverage** — Retrieval is engineered so every ingested source contributes at least 2 chunks to any query result, preventing newer or smaller documents from being silently drowned out.
- **Mock CRM ticket** — Answers, sources, and conflict notes auto-populate a support ticket form that can be assigned and prioritised.
- **Zero build step** — The frontend is a single `index.html` with inline CSS and JavaScript. Open it with Flask or any static server.

---

## Architecture

```
┌─────────────────────────────────────────────────────┐
│                     Browser                         │
│                   (index.html)                      │
│  Sidebar: Upload · Status · Sources                 │
│  Main: Query → Progress → Answer → Conflicts → CRM  │
└────────────────────┬────────────────────────────────┘
                     │ HTTP / JSON
                     ▼
┌─────────────────────────────────────────────────────┐
│          Flask REST API (port 5000)                  │
│                                                     │
│  POST /api/ingest   →  Parse → Embed → Store        │
│  POST /api/query    →  Search → Conflicts → Answer  │
│  POST /api/ticket   →  Mock CRM submission          │
│  GET  /api/status   →  Health + chunk count         │
│  POST /api/clear    →  Drop LanceDB table           │
└──────┬──────────────────────────┬───────────────────┘
       │                          │
       ▼                          ▼
┌─────────────┐          ┌─────────────────┐
│  LanceDB    │          │  Ollama (local) │
│  (on-disk   │          │                 │
│  vector DB) │          │  embeddinggemma │
│             │          │  llama3.2       │
└─────────────┘          └─────────────────┘
```

---

## Tech Stack

| Layer | Technology |
|---|---|
| Frontend | Vanilla HTML/CSS/JS (single file, no framework) |
| Backend | Python 3.11+, Flask |
| Vector DB | LanceDB (embedded, on-disk) |
| Embeddings | `embeddinggemma:latest` via Ollama |
| LLM | `llama3.2:latest` via Ollama |
| PDF parsing | pdfplumber |
| Excel parsing | pandas |
| Email parsing | Python standard library `email` |
| Schema | PyArrow |
| Inference runtime | Ollama |

---
## Data Flow

<img width="777" height="643" alt="image" src="https://github.com/user-attachments/assets/64395b6a-4dc7-4284-900b-f006288310de" />

---

## Project Structure

```
documind-ai/
├── agentic_rag_embeddinggemma.py   # Flask backend — all RAG logic + API routes
├── index.html                      # Self-contained frontend (inline CSS + JS)
├── requirements.txt                # Python dependencies
├── README.md
└── tmp/
    ├── lancedb/                    # LanceDB vector store (auto-created)
    └── uploads/                    # Temporary upload storage (auto-created)
```

---

## Prerequisites

Before running the project you need:

**1. Python 3.11 or newer**

```bash
python --version   # should be 3.11+
```

**2. Ollama installed and running**

Download from [https://ollama.com/download](https://ollama.com/download), then:

```bash
ollama serve   # starts the Ollama daemon on localhost:11434
```

**3. Required Ollama models pulled**

```bash
ollama pull embeddinggemma:latest
ollama pull llama3.2:latest
```

> These are the default models. You can swap them out in the configuration section at the top of `agentic_rag_embeddinggemma.py`.

---

## Installation

```bash
# 1. Clone the repository
git clone https://github.com/your-username/documind-ai.git
cd documind-ai

# 2. Create a virtual environment (recommended)
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt
```

**`requirements.txt`:**

```
flask
werkzeug
pdfplumber
pandas
openpyxl
lancedb
pyarrow
numpy
ollama
httpx
```

---

## Running the App

```bash
# Make sure Ollama is running first
ollama serve

# In a separate terminal, start the Flask server
python agentic_rag_embeddinggemma.py
```

Then open your browser at:

```
http://localhost:5000
```

The server will auto-create `tmp/lancedb/` and `tmp/uploads/` on first run. The embedding dimension is detected automatically from the model at startup — no manual configuration needed.

---

## How to Use



### Step 1 — Upload documents
<img width="381" height="949" alt="image" src="https://github.com/user-attachments/assets/324afaf6-9340-4391-a965-2732aa5e7720" />

Drag and drop (or click to browse) one or more files into the **Upload Sources** panel on the left sidebar. Supported formats: PDF, Excel, `.eml`, `.txt`.

### Step 2 — Set the document date

Use the **Document Date** picker to set the date for the batch you're uploading. This date is used for conflict resolution — the newer document always wins. For `.eml` files, the date is extracted automatically from the email header and overrides whatever you set here.

### Step 3 — Ingest

Click **➕ Ingest Files**. Each file is parsed into chunks, embedded, and stored in LanceDB. You'll see per-file chunk counts and any failures reported as toast notifications.

### Step 4 — Ask a question

Type any natural language question in the main query box, e.g.:

- *"What is our refund policy for bulk orders?"*
- *"What price did Acme Corp quote for 500 units of A4 paper?"*
- *"Has the delivery window for international orders changed recently?"*

Hit **🚀 Get Answer** or press `Ctrl+Enter`.
<img width="1480" height="767" alt="image" src="https://github.com/user-attachments/assets/08f2b96a-7604-42b8-925f-7d3b39b0f994" />


### Step 5 — Review the results

The results panel shows:

- **Answer** — A prose answer with inline source citations in `(Source: filename, section)` format.
- **Conflict report** (if any) — A table showing which sources disagree, with the trusted (newer) value highlighted and the overridden (older) value struck through.
- **Sources used** — A collapsible list of every chunk that contributed to the answer, with filename, section, date, vector distance, and a text preview.
- **CRM ticket** — Pre-filled with the question, answer, sources, and conflict notes. Assign it to a team member, set a priority, and submit.

---

## Pipeline Deep Dive

### 1. Document Ingestion & Parsing

Each file type has a dedicated parser that extracts text and attaches section-level metadata.

**PDF** — Uses `pdfplumber` to extract text page by page. Each page becomes one chunk tagged as `Page N`.

**Excel** — Uses `pandas` to read every sheet. The column headers are stored as a separate "Header" chunk so the LLM understands the structure. Each non-empty row becomes its own chunk as `Sheet 'X', Row N`.

**Email / Text** — Uses Python's standard `email` library. The email is split into paragraphs (separated by blank lines, minimum 40 characters). The `Date:` header is parsed and used as the document date, overriding the user-supplied date — this ensures email timestamps are always accurate for conflict resolution.

Every chunk carries these metadata fields:

| Field | Description |
|---|---|
| `id` | UUID, unique per chunk |
| `text` | Raw text content |
| `source` | Original filename |
| `format` | `pdf`, `excel`, or `email/text` |
| `section` | Page / sheet+row / paragraph number |
| `date` | Document date (ISO `YYYY-MM-DD`) |
| `vector` | Float32 embedding vector |

### 2. Embedding & Vector Storage

Chunks are embedded using `ollama.embeddings()` with the configured model. The embedding dimension is auto-detected by embedding a test string at startup — this means you can swap embedding models without touching any schema code. LanceDB will detect a dimension mismatch between the stored table and the current model and drop + recreate the table automatically with a warning.

Text is truncated to 2000 characters before embedding to stay within model token limits.

### 3. Retrieval Strategy

The retrieval function (`search()`) uses a two-phase approach to balance relevance with coverage:

**Phase 1 — Vector search.** A single embed call on the user's query fetches the top 10 most similar chunks across all sources by cosine distance.

**Phase 2 — Per-source top-up.** After the initial search, the function checks whether every ingested source has at least 2 chunks in the result set. If any source is under-represented, additional chunks are fetched specifically from that source using a filtered vector search. This is critical for conflict detection — if one of two contradicting documents is too semantically distant from the query to appear in the top 10, the conflict would be silently missed.

The final result list is sorted by vector distance before being handed to the LLM.

### 4. Conflict Detection

Conflict detection runs as a two-stage pipeline:

**Stage 1 — LLM identification.** The top 6 prose chunks (Excel rows are excluded because cell values are not policy statements) are sent to the LLM with a strict prompt. The prompt defines exactly what a "real conflict" means: two different source files, addressing the same business rule, with numerically or factually different values. The LLM is explicitly told to skip cases like "30 days" vs "30 calendar days" (same number, different wording) or cases where one source quotes another.

The LLM responds in a structured format:
```
CONFLICT: <description>
SOURCE_A: <filename> | DATE: <YYYY-MM-DD> | VALUE: <value>
SOURCE_B: <filename> | DATE: <YYYY-MM-DD> | VALUE: <value>
---
```
## (Twist no 1)
**Stage 2 — Python date resolution.** The Flask backend parses the LLM's output and resolves each conflict deterministically by comparing ISO date strings. The newer document is always marked as trusted. ISO format ensures correct lexicographic sorting. This stage is intentionally in Python rather than the LLM to guarantee deterministic, auditable results.

### 5. Answer Generation

The LLM receives all retrieved chunks in full (no truncation) along with the user's question. It is instructed to answer using only the provided context and to cite every factual claim in `(Source: filename, section)` format. If the context doesn't contain enough information, the model is instructed to say so explicitly rather than hallucinating.

Full text (not truncated summaries) is sent to the LLM because truncating policy clauses mid-sentence was found to produce incorrect answers during testing.

## (Twist no 2)
### 6. CRM Ticket Integration 
<img width="1509" height="862" alt="image" src="https://github.com/user-attachments/assets/2b831ebb-74f6-497e-b38e-3894f6a784a5" />

After every successful query, the answer, sources, conflict notes, and timestamp are pre-populated into a mock CRM ticket form. The form accepts an assignee email and priority level. On submission, the Flask backend generates a unique ticket ID (`TKT-XXXXXXXX`) and returns it. This is designed to be replaced with a real CRM API call (e.g., Freshdesk, Zendesk, Jira Service Management) by swapping out the `/api/ticket` route handler.

---

## API Reference

All endpoints accept and return JSON unless noted.

### `GET /api/status`

Returns current system state.

```json
{
  "ollama_running": true,
  "embed_dim": 2048,
  "chunk_count": 347,
  "sources": ["policy_2024.pdf", "quotation_acme.xlsx"],
  "embed_model": "embeddinggemma:latest",
  "llm_model": "llama3.2:latest"
}
```

### `POST /api/ingest`

Accepts `multipart/form-data`.

| Field | Type | Description |
|---|---|---|
| `files` | File[] | One or more files to ingest |
| `doc_date` | string | ISO date string `YYYY-MM-DD` |

Response:

```json
{
  "results": [
    { "filename": "policy.pdf", "inserted": 12, "failed": 0, "status": "ok" },
    { "filename": "bad.xlsx",   "error": "...",              "status": "error" }
  ]
}
```

### `POST /api/query`

```json
{ "query": "What is the bulk order refund window?" }
```

Response:

```json
{
  "query": "What is the bulk order refund window?",
  "answer": "The bulk order refund window is 30 days... (Source: policy_2024.pdf, Page 3)",
  "conflicts": [
    {
      "description": "Return window for bulk orders differs between sources.",
      "trusted_name": "policy_2024.pdf",
      "trusted_val": "30 days",
      "trusted_date": "2024-11-01",
      "overridden_name": "email_thread.eml",
      "overridden_val": "15 days",
      "overridden_date": "2023-06-14"
    }
  ],
  "sources": [
    {
      "source": "policy_2024.pdf",
      "section": "Page 3",
      "format": "pdf",
      "date": "2024-11-01",
      "distance": 0.1823,
      "preview": "Bulk orders are eligible for full refund within 30 days..."
    }
  ],
  "created": "2025-04-04 14:32"
}
```

`conflicts` is `null` when no conflicts are detected.

### `POST /api/clear`

Drops the LanceDB table and resets the in-memory table reference.

```json
{ "status": "cleared" }
```

### `POST /api/ticket`

```json
{ "assignee": "support@company.com", "priority": "High", "query": "..." }
```

Response:

```json
{
  "ticket_id": "TKT-A3F9B21C",
  "assignee": "support@company.com",
  "priority": "High",
  "created": "2025-04-04 14:35",
  "status": "submitted"
}
```

---

## Configuration

At the top of `agentic_rag_embeddinggemma.py`:

```python
EMBED_MODEL = "embeddinggemma:latest"   # Any Ollama embedding model
LLM_MODEL   = "llama3.2:latest"         # Any Ollama chat model
DB_PATH     = "tmp/lancedb"             # Where LanceDB stores its files
TABLE_NAME  = "sme_knowledge"           # LanceDB table name
UPLOAD_DIR  = "tmp/uploads"             # Temporary upload directory
```

To use a different embedding model, pull it with Ollama first and update `EMBED_MODEL`. On the next startup the dimension will be re-detected automatically. If the dimension differs from the existing table, the table will be dropped and recreated with a warning — you will need to re-ingest your documents.

---

## Supported File Formats

| Format | Extension | Parser | Notes |
|---|---|---|---|
| PDF | `.pdf` | pdfplumber | Text-based PDFs only; scanned PDFs (image-only) will yield empty chunks |
| Excel | `.xlsx`, `.xls` | pandas | All sheets are parsed; each row becomes a chunk |
| Email | `.eml` | Python `email` | Date extracted from `Date:` header automatically |
| Plain text | `.txt` | Python `email` fallback | Split into paragraphs; also handles `.eml` files that fail email parsing |

---

## Design Decisions

**Why LanceDB?** LanceDB is embedded (no separate server process), stores data on disk, supports filtered vector search, and has a clean Python API. For an SME deployment where simplicity matters, it beats running a separate Weaviate or Qdrant instance.

**Why Ollama?** Complete local inference. No API keys, no usage costs, no data leaving the network. Critical for businesses handling confidential supplier agreements or customer communications.

**Why not truncate chunks before sending to the LLM?** During development, truncating chunks to 500 characters caused the LLM to miss policy clauses that appeared later in the paragraph (e.g., "within 30 days" was cut off). Full text is always sent, accepting the higher token cost in exchange for accuracy.

**Why exclude Excel from conflict detection?** Excel rows are tabular data cells, not policy statements. A cell value like `"30"` in a pricing sheet is not in semantic conflict with `"30 days"` in a policy PDF. Including Excel in conflict detection produced a large number of spurious false positives.

**Why ISO date strings for conflict resolution?** ISO 8601 (`YYYY-MM-DD`) sorts correctly as plain strings without any date parsing. This makes the resolution logic simple, fast, and free of timezone edge cases.

**Why the per-source top-up in retrieval?** Vector similarity only surfaces chunks semantically close to the query. A conflict might involve a source whose content is phrased very differently from the question. The top-up guarantees every source gets at least 2 representatives in the LLM's context, making cross-document comparison reliable.

---

## Known Limitations

- **Scanned PDFs are not supported.** If your PDF is a scan (image of text with no embedded text layer), pdfplumber will extract nothing. You would need to add an OCR step (e.g., `pytesseract`) as a pre-processing stage.
- **Very large Excel files can be slow.** Every row becomes a chunk. A sheet with 10,000 rows produces 10,000 embedding calls. Consider pre-filtering or summarising large sheets before ingestion.
- **No authentication.** The Flask server has no login or API key protection. Do not expose port 5000 to the internet without adding auth (e.g., Flask-Login, a reverse proxy with HTTP Basic Auth, or a VPN).
- **Single-user session state.** The loaded sources list is stored in the LanceDB table itself; the frontend reconstructs it via `/api/status`. Multiple simultaneous users writing to the same table may see inconsistent state.
- **Conflict detection is LLM-dependent.** The quality of detected conflicts varies with the model. Smaller models (e.g., `llama3.2:1b`) may miss subtle contradictions or produce false positives. `llama3.2:3b` or larger is recommended.
- **No conversation memory.** Each query is independent. The LLM has no memory of previous questions in the session.

---

## Roadmap

- [ ] OCR support for scanned PDFs via `pytesseract`
- [ ] Authentication layer (API key or simple login)
- [ ] Real CRM integrations (Freshdesk, Zendesk, Jira)
- [ ] Multi-user support with per-user knowledge bases
- [ ] Conversation history (multi-turn Q&A)
- [ ] Document re-ingestion / version management (update a file without clearing the whole DB)
- [ ] Chunk size and overlap configuration via UI
- [ ] Export answer + sources as PDF report
- [ ] Webhook support for auto-ingesting new emails from a mailbox

---

## Contributing

Contributions are welcome. Please open an issue first to discuss what you'd like to change.

1. Fork the repository
2. Create a feature branch: `git checkout -b feature/your-feature-name`
3. Make your changes and add tests where applicable
4. Run a quick sanity check: upload a PDF and an email with a deliberate conflict, verify the conflict is detected and resolved correctly
5. Open a pull request with a clear description of what changed and why

---

## License

MIT License — see `LICENSE` for details.

---

<div align="center">
  <sub>Built with 🔥 using Ollama · LanceDB · Flask · pdfplumber · pandas</sub>
</div>

import streamlit as st
import pandas as pd
import pdfplumber
import email as email_lib
import uuid
import os
import re
import json
import numpy as np
import lancedb
import ollama
import httpx
import pyarrow as pa
from datetime import datetime
from pathlib import Path

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(page_title="DocuMind AI", page_icon="🔥", layout="wide")

EMBED_MODEL = "embeddinggemma:latest"
LLM_MODEL   = "llama3.2:latest"
DB_PATH     = "tmp/lancedb"
TABLE_NAME  = "sme_knowledge"

# ── Ollama health check ───────────────────────────────────────────────────────
def check_ollama_running() -> bool:
    try:
        httpx.get("http://localhost:11434", timeout=3)
        return True
    except Exception:
        return False

# ── Step 1: Detect real embedding dimension at startup ────────────────────────
@st.cache_resource
def get_embed_dim() -> int:
    if not check_ollama_running():
        st.error("❌ Ollama is not running! Start it with: ollama serve")
        st.stop()
    try:
        resp = ollama.embeddings(model=EMBED_MODEL, prompt="test")
        dim = len(resp["embedding"])
        return dim
    except Exception as e:
        st.error(f"Cannot reach Ollama embedding model '{EMBED_MODEL}': {e}")
        st.stop()

# ── Step 2: Always derive the schema from the real dimension ──────────────────
@st.cache_resource
def get_table():
    dim = get_embed_dim()
    db  = lancedb.connect(DB_PATH)

    schema = pa.schema([
        pa.field("id",      pa.string()),
        pa.field("text",    pa.string()),
        pa.field("source",  pa.string()),
        pa.field("format",  pa.string()),
        pa.field("section", pa.string()),
        pa.field("date",    pa.string()),
        pa.field("vector",  pa.list_(pa.float32(), dim)),
    ])

    if TABLE_NAME in db.table_names():
        tbl = db.open_table(TABLE_NAME)
        existing_schema = tbl.schema
        for field in existing_schema:
            if field.name == "vector":
                existing_dim = field.type.list_size
                if existing_dim != dim:
                    st.warning(
                        f"⚠️ Existing LanceDB table has dim={existing_dim} but "
                        f"current model outputs dim={dim}. Dropping and recreating table."
                    )
                    db.drop_table(TABLE_NAME)
                    tbl = db.create_table(TABLE_NAME, schema=schema)
                break
    else:
        tbl = db.create_table(TABLE_NAME, schema=schema)

    return tbl

# ── Embedding helper ──────────────────────────────────────────────────────────
def embed(text: str) -> list[float]:
    truncated = text[:2000]
    resp = ollama.embeddings(model=EMBED_MODEL, prompt=truncated)
    return resp["embedding"]

# ── Step 3: Chunked insertion with validation ─────────────────────────────────
def add_chunks(chunks: list[dict]) -> tuple[int, int]:
    """Returns (inserted, failed) counts."""
    tbl = get_table()
    dim = get_embed_dim()
    rows = []
    failed = 0

    for c in chunks:
        if not c["text"].strip():
            continue
        try:
            vec = embed(c["text"])
            if len(vec) != dim:
                failed += 1
                continue
            rows.append({
                "id":      str(uuid.uuid4()),
                "text":    c["text"].strip(),
                "source":  c["source"],
                "format":  c["format"],
                "section": c["section"],
                "date":    c.get("date", "1970-01-01"),
                "vector":  vec,
            })
        except Exception as e:
            failed += 1
            st.warning(f"Chunk embedding failed: {e}")

    if rows:
        tbl.add(rows)

    return len(rows), failed

# ── Step 4: Retrieval ─────────────────────────────────────────────────────────
def get_all_sources() -> list[str]:
    """Return list of every unique source filename currently in the DB."""
    tbl = get_table()
    if tbl.count_rows() == 0:
        return []
    rows = tbl.search().limit(10000).to_list()
    return list({r["source"] for r in rows})

def fetch_top_chunks_for_source(source: str, query_vec: list, n: int = 3) -> list[dict]:
    """Fetch the n most relevant chunks from a specific source via filtered search."""
    tbl = get_table()
    # Escape single quotes to avoid SQL injection in where clause
    safe_source = source.replace("'", "''")
    try:
        hits = (
            tbl.search(query_vec)
               .where(f"source = '{safe_source}'", prefilter=True)
               .limit(n)
               .to_list()
        )
        return hits
    except Exception:
        try:
            all_rows = tbl.search().limit(10000).to_list()
            source_rows = [r for r in all_rows if r["source"] == source]
            q = np.array(query_vec, dtype=np.float32)
            for r in source_rows:
                v = np.array(r["vector"], dtype=np.float32)
                r["_distance"] = float(np.linalg.norm(q - v))
            source_rows.sort(key=lambda x: x["_distance"])
            return source_rows[:n]
        except Exception:
            return []

def search(query: str, top_k: int = 10) -> list[dict]:
    """
    Efficient guaranteed-coverage retrieval:
    1. Single embed call for the user query (no hardcoded sub-queries)
    2. Vector search with top_k=10 to catch all relevant chunks
    3. Per-source top-up so every ingested source contributes ≥2 chunks
       (critical for conflict detection to work reliably)
    """
    tbl = get_table()
    if tbl.count_rows() == 0:
        return []

    query_vec = embed(query)

    seen_ids = set()
    results  = []

    try:
        hits = tbl.search(query_vec).limit(top_k).to_list()
        for h in hits:
            if h["id"] not in seen_ids:
                seen_ids.add(h["id"])
                results.append(h)
    except Exception as e:
        st.warning(f"Search error: {e}")

    # Per-source top-up — ensures conflict detection has material from every source
    all_sources = get_all_sources()
    for source in all_sources:
        source_chunks_in_results = [r for r in results if r["source"] == source]
        if len(source_chunks_in_results) < 2:
            needed = 2 - len(source_chunks_in_results)
            top_ups = fetch_top_chunks_for_source(source, query_vec, n=needed + 1)
            for chunk in top_ups:
                if chunk["id"] not in seen_ids:
                    seen_ids.add(chunk["id"])
                    results.append(chunk)

    results.sort(key=lambda x: x.get("_distance", 1.0))
    return results

# ── Parsers ───────────────────────────────────────────────────────────────────
def parse_pdf(file, filename: str, doc_date: str) -> list[dict]:
    chunks = []
    with pdfplumber.open(file) as pdf:
        for i, page in enumerate(pdf.pages):
            text = page.extract_text() or ""
            if text.strip():
                chunks.append({
                    "text":    text.strip(),
                    "source":  filename,
                    "format":  "pdf",
                    "section": f"Page {i+1}",
                    "date":    doc_date,
                })
    return chunks

def parse_excel(file, filename: str, doc_date: str) -> list[dict]:
    chunks = []
    xls = pd.ExcelFile(file)
    for sheet in xls.sheet_names:
        df = xls.parse(sheet).fillna("")
        col_summary = f"Sheet '{sheet}' columns: {', '.join(str(c) for c in df.columns)}"
        chunks.append({
            "text":    col_summary,
            "source":  filename,
            "format":  "excel",
            "section": f"Sheet '{sheet}' — Header",
            "date":    doc_date,
        })
        for idx, row in df.iterrows():
            row_text = " | ".join(
                f"{col}: {val}" for col, val in row.items() if str(val).strip()
            )
            if row_text.strip():
                chunks.append({
                    "text":    row_text,
                    "source":  filename,
                    "format":  "excel",
                    "section": f"Sheet '{sheet}', Row {idx + 2}",
                    "date":    doc_date,
                })
    return chunks

def parse_email_or_text(file, filename: str, doc_date: str) -> list[dict]:
    raw = file.read()
    resolved_date = doc_date

    try:
        msg      = email_lib.message_from_bytes(raw)
        subject  = msg.get("Subject", "No Subject")
        sender   = msg.get("From", "Unknown")
        date_hdr = msg.get("Date", "")
        body     = ""

        if msg.is_multipart():
            for part in msg.walk():
                if part.get_content_type() == "text/plain":
                    body += part.get_payload(decode=True).decode(errors="replace")
        else:
            payload = msg.get_payload(decode=True)
            if payload:
                body = payload.decode(errors="replace")
            else:
                body = str(msg.get_payload())

        # Always prefer the email header Date — it's the actual send date
        if date_hdr:
            try:
                from email.utils import parsedate_to_datetime
                resolved_date = parsedate_to_datetime(date_hdr).strftime("%Y-%m-%d")
            except Exception:
                m = re.search(r"(\d{1,2}\s+\w+\s+\d{4})", date_hdr)
                if m:
                    try:
                        from datetime import datetime as dt
                        resolved_date = dt.strptime(m.group(1), "%d %b %Y").strftime("%Y-%m-%d")
                    except Exception:
                        pass

        full_text = f"Subject: {subject}\nFrom: {sender}\nDate: {date_hdr}\n\n{body}"
    except Exception:
        full_text = raw.decode(errors="replace")

    paragraphs = [p.strip() for p in full_text.split("\n\n") if len(p.strip()) > 40]
    return [
        {
            "text":    para,
            "source":  filename,
            "format":  "email/text",
            "section": f"Paragraph {i+1}",
            "date":    resolved_date,
        }
        for i, para in enumerate(paragraphs)
    ]

# ── Conflict detection ────────────────────────────────────────────────────────
def detect_conflicts(results: list[dict]) -> str | None:
    """
    Two-stage conflict detection:
    Stage 1 — LLM identifies ONLY genuine numerical/factual contradictions.
    Stage 2 — Python resolves each conflict by date (newer = authoritative).

    Only prose docs (PDF, email) are checked — Excel rows are excluded
    because tabular cell values are not policy statements.

    IMPORTANT: Full chunk text is sent (no truncation) so dates, numbers,
    and policy clauses are never cut off mid-sentence.
    """
    policy_results = [r for r in results if r.get("format") != "excel"]

    # Need at least 2 different sources to detect a conflict
    if len({r["source"] for r in policy_results}) < 2:
        return None

    # Cap to 6 chunks but send FULL text — truncation caused missed values
    policy_results = policy_results[:6]

    context = "\n\n".join([
        f"[Source: {r['source']} | Date: {r['date']} | Section: {r['section']}]\n{r['text']}"
        for r in policy_results
    ])

    detection_prompt = f"""You are a business document auditor. Find REAL conflicts only.

DEFINITION — A REAL CONFLICT requires ALL of these to be true:
  1. Two DIFFERENT source files (different filenames)
  2. Both address the EXACT SAME business rule or product
  3. They state NUMERICALLY OR FACTUALLY DIFFERENT values

NOT a conflict — do NOT report:
  - "30 days" vs "30 calendar days"  → same number, different wording, SKIP
  - "15 CALENDAR DAYS" vs "15 days"  → same number, different wording, SKIP
  - One source has more detail than another → SKIP
  - Different rules for different order types (bulk vs standard) → SKIP
  - An email quoting or acknowledging a policy → SKIP

ONLY report when the NUMBERS are genuinely different for the same rule.
Example worth reporting: policy PDF says 30 days for bulk orders, but an email says 15 days for bulk orders.

For each real conflict, use EXACTLY this format:
CONFLICT: <one sentence — what rule contradicts and the two different values>
SOURCE_A: <exact filename> | DATE: <YYYY-MM-DD> | VALUE: <exact value>
SOURCE_B: <exact filename> | DATE: <YYYY-MM-DD> | VALUE: <exact value>
---

If there are zero real conflicts, respond with exactly: NO_CONFLICT

Passages:
{context}
"""

    try:
        resp = ollama.chat(
            model=LLM_MODEL,
            messages=[{"role": "user", "content": detection_prompt}]
        )
        raw = resp["message"]["content"].strip()
    except Exception as e:
        return f"Conflict detection error: {e}"

    # Robust NO_CONFLICT check — handle exact match AND short responses
    # where the model adds minor punctuation
    if raw.upper().strip() == "NO_CONFLICT":
        return None
    if "NO_CONFLICT" in raw.upper() and len(raw) < 30:
        return None

    resolved_blocks = []
    blocks = [b.strip() for b in raw.split("---") if b.strip()]

    for block in blocks:
        if block.upper().strip() == "NO_CONFLICT":
            continue

        lines = {
            line.split(":")[0].strip(): ":".join(line.split(":")[1:]).strip()
            for line in block.splitlines()
            if ":" in line
        }

        conflict_desc = lines.get("CONFLICT", "")
        src_a_raw     = lines.get("SOURCE_A", "")
        src_b_raw     = lines.get("SOURCE_B", "")

        if not conflict_desc or not src_a_raw or not src_b_raw:
            continue

        def parse_source(raw_str: str) -> tuple[str, str, str]:
            parts = {
                p.split(":")[0].strip(): ":".join(p.split(":")[1:]).strip()
                for p in raw_str.split("|") if ":" in p
            }
            filename = raw_str.split("|")[0].strip()
            return (
                filename,
                parts.get("DATE", "1970-01-01").strip(),
                parts.get("VALUE", "").strip(),
            )

        name_a, date_a, val_a = parse_source(src_a_raw)
        name_b, date_b, val_b = parse_source(src_b_raw)

        # Deterministic winner: ISO date strings sort correctly as strings
        if date_a >= date_b:
            trusted_name, trusted_val, trusted_date         = name_a, val_a, date_a
            overridden_name, overridden_val, overridden_date = name_b, val_b, date_b
        else:
            trusted_name, trusted_val, trusted_date         = name_b, val_b, date_b
            overridden_name, overridden_val, overridden_date = name_a, val_a, date_a

        block_md = (
            f"**⚠️ Conflict:** {conflict_desc}\n\n"
            f"| | Source | Date | Value |\n"
            f"|---|---|---|---|\n"
            f"| ✅ **Trusted** | `{trusted_name}` | {trusted_date} | **{trusted_val}** |\n"
            f"| ~~Overridden~~ | `{overridden_name}` | {overridden_date} | ~~{overridden_val}~~ |\n\n"
            f"**Reason:** `{trusted_name}` is dated **{trusted_date}**, which is more recent than "
            f"`{overridden_name}` ({overridden_date}). Per policy, the newer document takes precedence."
        )
        resolved_blocks.append(block_md)

    return "\n\n---\n\n".join(resolved_blocks) if resolved_blocks else None

# ── Answer generation ─────────────────────────────────────────────────────────
def generate_answer(query: str, results: list[dict]) -> str:
    """
    Uses ALL retrieved chunks with FULL text (no truncation).
    This matches the original code's behaviour that produced correct answers —
    truncating to 500 chars was cutting policy clauses off mid-sentence.
    """
    context = "\n\n".join([
        f"[Source: {r['source']} | Section: {r['section']} | Date: {r['date']}]\n{r['text']}"
        for r in results
    ])
    prompt = f"""You are a helpful knowledge assistant for SwiftSupply Co., an office supplies SME.

Answer the question using ONLY the context provided below.
For every factual claim, cite the source in this format: (Source: <filename>, <section>)
If the context does not contain enough information to answer, say so clearly.

Context:
{context}

Question: {query}

Answer:"""
    try:
        resp = ollama.chat(
            model=LLM_MODEL,
            messages=[{"role": "user", "content": prompt}]
        )
        return resp["message"]["content"].strip()
    except Exception as e:
        return f"Answer generation error: {e}"

# ── Session state ─────────────────────────────────────────────────────────────
for key, default in [
    ("loaded_files", []),
    ("ticket", None),
    ("total_chunks", 0),
]:
    if key not in st.session_state:
        st.session_state[key] = default

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("📁 Upload Knowledge Sources")

    if not check_ollama_running():
        st.error("❌ Ollama not running! Run: `ollama serve`")
        st.stop()

    dim = get_embed_dim()
    st.caption(f"✅ Embedding model ready (dim={dim})")
    row_count = get_table().count_rows()
    st.caption(f"📦 {row_count} chunks in knowledge base")

    uploaded_files = st.file_uploader(
        "Upload PDF, Excel, Email (.eml) or Text files",
        type=["pdf", "xlsx", "xls", "eml", "txt"],
        accept_multiple_files=True,
    )
    doc_date = st.date_input("Document date", value=datetime.today())

    if st.button("➕ Ingest Files", type="primary"):
        if not uploaded_files:
            st.error("Please upload at least one file.")
        else:
            for f in uploaded_files:
                fname = f.name
                if fname in st.session_state.loaded_files:
                    st.warning(f"Already loaded: {fname}")
                    continue

                date_str = doc_date.strftime("%Y-%m-%d")
                ext      = Path(fname).suffix.lower()

                with st.spinner(f"Parsing {fname}…"):
                    if ext == ".pdf":
                        chunks = parse_pdf(f, fname, date_str)
                    elif ext in (".xlsx", ".xls"):
                        chunks = parse_excel(f, fname, date_str)
                    else:
                        chunks = parse_email_or_text(f, fname, date_str)

                with st.spinner(f"Embedding {len(chunks)} chunks from {fname}…"):
                    inserted, failed = add_chunks(chunks)

                st.session_state.loaded_files.append(fname)
                status = f"✅ {fname} — {inserted} chunks ingested"
                if failed:
                    status += f" ({failed} failed)"
                st.success(status)

            st.rerun()

    st.divider()
    if st.button("🗑️ Clear Knowledge Base", type="secondary"):
        try:
            db = lancedb.connect(DB_PATH)
            if TABLE_NAME in db.table_names():
                db.drop_table(TABLE_NAME)
            st.session_state.loaded_files = []
            st.session_state.ticket = None
            st.cache_resource.clear()
            st.success("Knowledge base cleared.")
            st.rerun()
        except Exception as e:
            st.error(f"Clear failed: {e}")

    if st.session_state.loaded_files:
        st.subheader("📚 Loaded Sources")
        for i, name in enumerate(st.session_state.loaded_files, 1):
            st.markdown(f"{i}. `{name}`")

# ── Main UI ───────────────────────────────────────────────────────────────────
st.title("🔥 DocuMind AI — SME Knowledge Agent")
st.markdown(
    "Ask any question about your uploaded documents. "
    "The agent retrieves across all formats, cites sources, and flags conflicts automatically."
)

query = st.text_input(
    "💬 Ask a question:",
    placeholder="What is our refund policy for bulk orders placed by Acme Corp last month?"
)

if st.button("🚀 Get Answer", type="primary"):
    if not query:
        st.error("Please enter a question.")
    elif not st.session_state.loaded_files:
        st.warning("Upload and ingest at least one document first.")
    else:
        with st.spinner("🔍 Searching knowledge base across all sources…"):
            results = search(query)

        if not results:
            st.error("No relevant chunks found. Check that ingestion succeeded (see chunk counts in sidebar).")
        else:
            with st.expander(f"🔎 Retrieved {len(results)} chunks from knowledge base", expanded=False):
                for r in results:
                    st.markdown(
                        f"**{r['source']}** › {r['section']} *(date: {r['date']}, "
                        f"distance: {r.get('_distance', 'n/a'):.4f})*"
                    )
                    st.caption(r["text"][:300] + ("…" if len(r["text"]) > 300 else ""))
                    st.divider()

            with st.spinner("⚖️ Checking for conflicts across sources…"):
                conflict_report = detect_conflicts(results)

            if conflict_report:
                st.warning("⚠️ **Conflict Detected Across Sources**")
                with st.expander("🔍 Conflict Details — click to expand", expanded=True):
                    st.markdown(conflict_report)

            with st.spinner("🤖 Generating cited answer…"):
                answer = generate_answer(query, results)

            st.markdown("### 💡 Answer")
            st.markdown(answer)

            with st.expander("📎 Sources Used"):
                seen = set()
                for r in results:
                    key = (r["source"], r["section"])
                    if key not in seen:
                        icon = {"pdf": "📄", "excel": "📊", "email/text": "📧"}.get(r["format"], "📁")
                        st.markdown(
                            f"{icon} **{r['source']}** › {r['section']} &nbsp;|&nbsp; "
                            f"dated `{r['date']}` &nbsp;|&nbsp; format: `{r['format']}`"
                        )
                        seen.add(key)

            st.session_state.ticket = {
                "query":    query,
                "answer":   answer,
                "sources":  [{"source": r["source"], "section": r["section"]} for r in results],
                "conflict": conflict_report or "None detected",
                "created":  datetime.now().strftime("%Y-%m-%d %H:%M"),
            }

# ── Mock CRM Support Ticket ───────────────────────────────────────────────────
if st.session_state.ticket:
    st.divider()
    st.subheader("🎫 Auto-Generated Support Ticket (Mock CRM)")
    t = st.session_state.ticket
    with st.form("crm_ticket"):
        st.text_input("Issue / Query",  value=t["query"],  disabled=True)
        st.text_area("AI Response",     value=t["answer"], height=150, disabled=True)
        st.text_area(
            "Sources Cited",
            value="\n".join([f"{s['source']} › {s['section']}" for s in t["sources"]]),
            disabled=True,
        )
        st.text_area("Conflict Notes",  value=t["conflict"], disabled=True)
        st.text_input("Ticket Created", value=t["created"],  disabled=True)
        assignee  = st.text_input("Assign To", placeholder="employee@company.com")
        priority  = st.selectbox("Priority", ["Low", "Medium", "High", "Critical"])
        submitted = st.form_submit_button("📨 Submit Ticket")
        if submitted:
            st.success(f"✅ Ticket submitted! Assigned to: {assignee or 'Unassigned'} | Priority: {priority}")

# ── How it works ──────────────────────────────────────────────────────────────
with st.expander("📖 How This Works"):
    st.markdown(f"""
**Live System Stats:**
- Embedding model: `{EMBED_MODEL}` (dim={dim})
- LLM: `{LLM_MODEL}`
- Chunks in DB: `{get_table().count_rows()}`

**Pipeline:**
1. **Ingest** — Upload PDF, Excel, `.eml`, or `.txt` with a document date
2. **Parse** — Each format has a dedicated parser with section-level metadata
3. **Embed** — `{EMBED_MODEL}` embeds each chunk; dimension is auto-detected at startup
4. **Retrieval** — Single-query vector search (top 10); every source guaranteed ≥2 chunks for conflict coverage
5. **Conflict Detection** — LLM checks prose sources for genuine contradictions using full text; Python resolves winner by date
6. **Answer + Citation** — `{LLM_MODEL}` answers using all retrieved chunks with full text, citing source and section
7. **CRM Ticket** — Answer, sources, and conflict notes auto-populate a support ticket form
""")

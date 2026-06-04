# Implementation Plan — RAG Service for Board Game Rules

> **Goal**: answer a question **in French**, within a few seconds, about the rules of a board game, using the official rulebook PDFs (written **in English**). Start with 1 game, with an architecture that scales to dozens of games. Free cloud hosting (local network as fallback).
>
> **Note on language**: the codebase, comments, and documentation are written in **English**. Only the end-user interaction (questions and generated answers) is in **French**.
>
> **Stack reference date**: June 2026.

---

## Table of Contents

1. [Architecture Overview](#1-architecture-overview)
2. [Recommended Tech Stack (June 2026)](#2-recommended-tech-stack-june-2026)
3. [PDF Ingestion](#3-pdf-ingestion)
4. [RAG Pipeline (Retrieval + Generation)](#4-rag-pipeline-retrieval--generation)
5. [User Interface](#5-user-interface)
6. [Deployment](#6-deployment)
7. [Project Structure](#7-project-structure)
8. [Implementation Roadmap](#8-implementation-roadmap)
9. [Free-Tier Quotas and Limits](#9-free-tier-quotas-and-limits)

---

## 1. Architecture Overview

The system has two flows: an **offline (ingestion)** flow, run once per game added, and an **online (question/answer)** flow, run on every question.

```mermaid
flowchart TB
    subgraph Offline["Ingestion (offline, once per game)"]
        PDF[Rulebook PDF, EN] --> EX[Text extraction<br/>Docling: native + OCR]
        EX --> CH[Chunking<br/>+ game metadata]
        CH --> EMB1[Embeddings<br/>gemini-embedding-001]
        EMB1 --> VDB[(Cloud vector store<br/>Qdrant)]
    end

    subgraph Online["Question / Answer (online)"]
        Q[French question + selected game] --> EMB2[Embed query]
        EMB2 --> SEARCH[Game-filtered<br/>vector search]
        VDB --> SEARCH
        SEARCH --> CTX[Top-k chunks]
        CTX --> LLM[Gemini 3.5 Flash<br/>French answer]
        LLM --> ANS[French answer + sources]
    end
```

**Key principles:**
- **Cross-lingual**: documents are in English, questions and answers in French. We rely on a **multilingual** embedding model so both languages share the same vector space, and we force French output through the LLM system prompt.
- **Per-game filtering**: every chunk carries a `game_id` payload. Vector search is restricted to the game selected by the user (server-side filter in the vector store).
- **Persistence**: the vector store is a separate cloud service, decoupling the indexed data from the app host (which may be ephemeral / restart).

---

## 2. Recommended Tech Stack (June 2026)

| Component | Recommended choice | Alternative | Rationale |
|---|---|---|---|
| **Language** | Python 3.12+ | — | Most mature RAG ecosystem |
| **Orchestration** | LangChain | LlamaIndex, or no framework | Thin glue; the pipeline is simple enough to keep dependencies light |
| **PDF extraction** | **Docling** (IBM) | PyMuPDF + Tesseract | 2026 standard: handles native + scanned PDFs, built-in OCR, tables and layout, Markdown output |
| **Embeddings** | **`gemini-embedding-001`** (API) | EmbeddingGemma (local, free) | Top of the multilingual MTEB leaderboard; strong EN↔FR alignment |
| **Vector store** | **Qdrant Cloud** (free tier, 1 GB) | Pinecone free, pgvector | Payload filtering, persistent, generous free tier |
| **LLM (generation)** | **`gemini-3.5-flash`** (free tier) | `gemini-2.5-flash`, `gemini-2.5-flash-lite` | Most capable Flash model; best reasoning on subtle rules. Tighter free-tier quota — model is configurable |
| **Gemini SDK** | **`google-genai`** | — | The current unified SDK (replaces the deprecated `google-generativeai`) |
| **UI** | Streamlit | Gradio | Selector + text field in a few lines; mobile-friendly |
| **Hosting** | Hugging Face Spaces (free) | Render free, local network | Native Streamlit support, public URL |
| **Config / secrets** | `python-dotenv` + env vars | — | Keeps API keys out of the code |

### LLM choice — free models (June 2026)

> ⚠️ `gemini-2.0-flash` has been **shut down**. Use a current model.

- **`gemini-3.5-flash`** — *recommended default*: the most capable Flash model ("sustained frontier-level intelligence", stable, knowledge cutoff Jan 2025), best for subtle rule reasoning, excellent French. As Google's top Flash model its **free-tier daily quota is tighter** than the 2.5 family — expect roughly a few dozen to ~100 requests/day. Exact numbers are only visible in AI Studio once signed in.
- **`gemini-2.5-flash`**: strong reasoning, more generous free tier (~250 requests/day). Good fallback if you hit the 3.5 rate limit.
- **`gemini-2.5-flash-lite`**: fastest and cheapest; ~1,000 requests/day free for higher traffic.

The model is set via the `LLM_MODEL` env var, so switching requires no code change. Start on `gemini-3.5-flash`; fall back to `gemini-2.5-flash` if you hit the daily limit.

Get a free key from [Google AI Studio](https://aistudio.google.com/apikey).

### Embeddings choice — `gemini-embedding-001`

`gemini-embedding-001` leads the multilingual MTEB benchmark and aligns English documents with French queries very well. It supports Matryoshka dimensions (e.g. 3072 / 1536 / 768); we use **768** to keep the Qdrant footprint small. Each query costs one embedding call (separate free-tier quota from generation).

> **Fully-free alternative**: Google's **EmbeddingGemma** (~300M, on-device, multilingual, Matryoshka) runs locally with no API quota. Switch to it if you want zero embedding-API usage or offline ingestion.

### Managed-RAG note

Gemini now offers a built-in **File Search** managed RAG tool. We deliberately keep a **custom Qdrant pipeline** for full control over chunking, per-game filtering, and persistence, and to stay vendor-portable. File Search is a valid shortcut if you later prefer to offload retrieval to Google.

---

## 3. PDF Ingestion

Offline step, run via a CLI script (`ingest.py`) whenever a game is added.

### 3.1 Ingestion pipeline

```mermaid
flowchart LR
    A[PDF] --> B[Docling convert<br/>auto OCR for scanned pages]
    B --> C[Structured text<br/>Markdown + page refs]
    C --> D[Chunking]
    D --> E[Embeddings<br/>gemini-embedding-001]
    E --> F[(Upsert to Qdrant<br/>with metadata)]
```

### 3.2 Extraction with Docling

Docling auto-detects scanned pages and applies OCR, so we no longer maintain a manual "native vs scanned" heuristic. Each text item carries **provenance** information, including its **page number**, which we keep so every answer can cite the exact rulebook page (a hard requirement to verify the RAG did not invent a rule).

```python
from docling.document_converter import DocumentConverter

converter = DocumentConverter()  # OCR enabled by default for image-only pages
document = converter.convert("data/pdfs/catan_rules_en.pdf").document

# Group text by provenance page number -> list[PageText(page, text)]
pages = {}
for item in document.texts:
    if item.text and item.prov:
        pages.setdefault(item.prov[0].page_no, []).append(item.text)
```

> **System prerequisite**: Docling bundles its OCR engine; no separate Tesseract install is strictly required, though installing Tesseract can improve results for some scanned documents.

### 3.3 Chunking

- **Strategy**: `RecursiveCharacterTextSplitter` (LangChain), applied **per page** so each chunk inherits its source page number.
- **Size**: ~800–1000 characters, **overlap** ~150 characters to avoid cutting a rule in half.
- **Separators**: prefer section breaks (`\n\n`, headings) to keep coherent rule units.

```python
from langchain_text_splitters import RecursiveCharacterTextSplitter

splitter = RecursiveCharacterTextSplitter(
    chunk_size=900,
    chunk_overlap=150,
    separators=["\n\n", "\n", ". ", " ", ""],
)
# Split each page individually to keep the page number on every chunk
chunks = [piece for page in pages for piece in splitter.split_text(page.text)]
```

### 3.4 Metadata (key for multi-game)

Each chunk is stored with a payload:

```json
{
  "game_id": "catan",
  "game_name": "CATAN",
  "source_file": "catan_rules_en.pdf",
  "page": 4,
  "chunk_index": 12,
  "text": "..."
}
```

`game_id` enables **search-time filtering**; `page` and `source_file` enable **source citation** in the answer.

### 3.5 Indexing into Qdrant

```python
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct

client = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY)

if not client.collection_exists("boardgames"):
    client.create_collection(
        collection_name="boardgames",
        vectors_config=VectorParams(size=768, distance=Distance.COSINE),
    )

client.upsert(collection_name="boardgames", points=points)
```

> A single `boardgames` collection holds all games; isolation is done via the `game_id` filter. This is simpler than one collection per game and stays performant at the target scale.

---

## 4. RAG Pipeline (Retrieval + Generation)

Online step, triggered on every question.

### 4.1 Game-filtered retrieval

```python
from google import genai
from qdrant_client.models import Filter, FieldCondition, MatchValue

genai_client = genai.Client(api_key=GEMINI_API_KEY)

def embed_query(text: str) -> list[float]:
    resp = genai_client.models.embed_content(
        model="gemini-embedding-001",
        contents=text,
        config={"task_type": "RETRIEVAL_QUERY", "output_dimensionality": 768},
    )
    return resp.embeddings[0].values

def retrieve(question_fr: str, game_id: str, k: int = 5):
    return qdrant.search(
        collection_name="boardgames",
        query_vector=embed_query(question_fr),
        query_filter=Filter(
            must=[FieldCondition(key="game_id", match=MatchValue(value=game_id))]
        ),
        limit=k,
    )
```

> **Task types matter**: use `RETRIEVAL_QUERY` when embedding questions and `RETRIEVAL_DOCUMENT` when embedding chunks during ingestion. Both must use the same `output_dimensionality`.

### 4.2 Prompt construction and generation

The system prompt forces a **French** answer, grounded **only** in the provided context, **mandates citing the rulebook page** of every rule (so the user can verify it and detect any hallucination), and admits when information is missing (anti-hallucination).

```python
SYSTEM_PROMPT = """You are an expert assistant for board game rules.
Always answer in French, clearly and concisely, relying ONLY on the provided
context (excerpts from the official rulebook, written in English).
Each context excerpt is prefixed with its rulebook page, e.g. "[page 4]".
You MUST cite the source page(s) in your answer, for example: "(voir page 4)".
This page citation is mandatory so the user can verify the rule in the rulebook.
If the answer is not in the context, say so explicitly and do not invent a rule.
Do not make assumptions beyond the context."""

def build_prompt(question_fr, chunks):
    context = "\n\n---\n\n".join(
        f"[page {c.payload['page']}] {c.payload['text']}" for c in chunks
    )
    return f"CONTEXT:\n{context}\n\nQUESTION: {question_fr}\n\nANSWER (in French):"
```

```python
def answer(question_fr, game_id):
    chunks = retrieve(question_fr, game_id)
    resp = genai_client.models.generate_content(
        model="gemini-3.5-flash",
        contents=build_prompt(question_fr, chunks),
        config={"system_instruction": SYSTEM_PROMPT},
    )
    return resp.text, chunks  # answer + sources (pages)
```

### 4.3 Source display

Return the list of pages/excerpts used alongside the answer, so the user can quickly verify in the rulebook when in doubt.

### 4.4 Latency optimizations ("answer in a few seconds")

- Reuse a single `genai.Client` and Qdrant client (singletons; no per-request re-init).
- `k = 4–6` chunks is enough; avoid overloading the context.
- Use a **flash-class** model (`gemini-2.5-flash` / `flash-lite`).
- Optional: cache frequent questions (Streamlit `@st.cache_data`).

---

## 5. User Interface

A **Streamlit** app: a game selector (populated dynamically from the `game_id`s present in the store) and a question field.

```python
import streamlit as st

st.set_page_config(page_title="Board Game Rules", page_icon="🎲")
st.title("🎲 Board game rules assistant")

games = list_games()  # read available games from Qdrant
game = st.selectbox("Choose the game", options=games, format_func=lambda g: g["name"])

question = st.text_input("Your question (in French)")

if st.button("Ask", type="primary") and question:
    with st.spinner("Searching the rules..."):
        response, sources = answer(question, game["id"])
    st.markdown(response)
    with st.expander("Sources"):
        for s in sources:
            st.caption(f"Page {s.payload['page']} — {s.payload['game_name']}")
```

**Characteristics:**
- Responsive by default (usable on phone/tablet at the game table).
- **Public** access: no authentication.
- `@st.cache_resource` to load clients once.

---

## 6. Deployment

### 6.1 Recommended — Hugging Face Spaces (free)

Native Streamlit support, free, public URL, automatic restarts. Since data lives in Qdrant Cloud, an ephemeral Space does not affect the index.

**Steps:**
1. Create a Space → **Streamlit** SDK.
2. Push the code (`app.py`, `requirements.txt`, `src/` modules).
3. Add secrets under **Settings → Secrets**: `MISTRAL_API_KEY`, `QDRANT_URL`, `QDRANT_API_KEY`.
4. The Space builds and exposes a public URL.

> Using `mistral-embed` (API) means no large local model to load, so even the smallest free Space tier is sufficient. The Space installs only `requirements.txt` (runtime deps); the heavy ingestion libraries in `requirements-ingest.txt` (Docling, OCR) run locally only.

### 6.2 Alternative — Render (free tier)

- Python **Web Service**, start command:
  `streamlit run app.py --server.port $PORT --server.address 0.0.0.0`
- Environment variables for secrets.
- ⚠️ The free tier **sleeps** after inactivity (cold start of tens of seconds).

### 6.3 Fallback — Local network

If no free cloud option fits (quotas, resources), run on a machine on the local network:

```bash
streamlit run app.py --server.address 0.0.0.0 --server.port 8501
```

Reachable from other devices via `http://<local-ip>:8501`. Qdrant can then run locally via Docker:

```bash
docker run -p 6333:6333 -v $(pwd)/qdrant_storage:/qdrant/storage qdrant/qdrant
```

### 6.4 Options summary

| Option | Cost | Data persistence | Cold start | Verdict |
|---|---|---|---|---|
| HF Spaces + Qdrant Cloud | Free | Yes (Qdrant) | Low | ✅ Recommended |
| Render free + Qdrant Cloud | Free | Yes (Qdrant) | High | Acceptable |
| Local network + Qdrant Docker | Free | Yes (volume) | None | Fallback |

---

## 7. Project Structure

```text
bg-rag/
├── README.md
├── PLAN.md
├── pyproject.toml              # or requirements.txt
├── .env.example                # template for environment variables
├── .gitignore
├── app.py                      # Streamlit UI (entry point)
├── data/
│   └── pdfs/                   # source PDFs (e.g. catan_rules_en.pdf)
├── src/
│   ├── __init__.py
│   ├── config.py               # env vars / constants
│   ├── extract.py              # Docling PDF extraction (native + OCR)
│   ├── chunk.py                # splitting + metadata
│   ├── embeddings.py           # gemini-embedding-001 wrapper
│   ├── vector_store.py         # Qdrant client: init, upsert, search, list_games
│   ├── llm.py                  # Gemini generation wrapper (google-genai)
│   └── rag.py                  # retrieve + build_prompt + answer
├── scripts/
│   └── ingest.py               # CLI to ingest one game
└── tests/
    ├── test_chunk.py
    └── test_rag.py
```

### 7.1 Dependencies (`requirements.txt`)

```text
langchain
langchain-text-splitters
docling
qdrant-client
google-genai
streamlit
python-dotenv
```

### 7.2 Environment variables (`.env.example`)

```dotenv
GEMINI_API_KEY=your_gemini_key
QDRANT_URL=https://xxxx.cloud.qdrant.io
QDRANT_API_KEY=your_qdrant_key
EMBEDDING_MODEL=gemini-embedding-001
LLM_MODEL=gemini-3.5-flash
QDRANT_COLLECTION=boardgames
```

### 7.3 Ingestion CLI usage

```bash
# Add a game to the index
python scripts/ingest.py \
    --pdf data/pdfs/catan_rules_en.pdf \
    --game-id catan \
    --game-name "CATAN"
```

---

## 8. Implementation Roadmap

Suggested order; each step is independently testable:

1. **Project setup**: structure, `requirements.txt`, `.env`, `config.py`.
2. **Extraction** (`extract.py`): Docling convert to Markdown. Test on one native and one scanned PDF.
3. **Chunking** (`chunk.py`): splitting + metadata. Verify sizes/overlap.
4. **Embeddings** (`embeddings.py`): `gemini-embedding-001` with correct task types and dimensionality.
5. **Vector store** (`vector_store.py`): create collection, upsert, filtered search, `list_games`.
6. **Ingestion CLI** (`ingest.py`): chain steps 2→5 on the first game.
7. **RAG** (`rag.py` + `llm.py`): filtered retrieval + French generation + sources.
8. **UI** (`app.py`): game selector + question + answer/sources display.
9. **Deployment**: HF Spaces + Qdrant Cloud, secrets, public test.
10. **Iterate**: add a 2nd game to validate multi-game; tune `chunk_size`/`k`/prompt.

---

## 9. Free-Tier Quotas and Limits

> ⚠️ Free-tier numbers fluctuate. Verify the exact values in [AI Studio → Rate limits](https://aistudio.google.com/rate-limit) once signed in. Values below are approximate as of June 2026.

Each question costs **2 calls**: one embedding (`gemini-embedding-001`) + one generation (`gemini-3.5-flash`). The **per-day (RPD)** limit of each model is the binding constraint.

| Service | Free tier | Approx. limit |
|---|---|---|
| `gemini-3.5-flash` (generation) | Free tier | Tighter (top Flash model); ~a few dozen–100 requests/day |
| `gemini-2.5-flash` (generation) | Free tier | ~10 RPM, ~250 requests/day |
| `gemini-2.5-flash-lite` (generation) | Free tier | ~15 RPM, ~1,000 requests/day |
| `gemini-embedding-001` (embeddings) | Free tier | ~100 RPM, ~1,000 requests/day |
| **Qdrant Cloud** | Free cluster, 1 GB | ~1 GB of vectors (ample for dozens of rulebooks) |
| **Hugging Face Spaces** | Free CPU tier | Shared CPU/RAM; fine since embeddings are API-based |

**In practice:**
- With `gemini-3.5-flash`: tighter daily cap, but enough for in-game use (a few dozen questions per session). Exact quota visible in AI Studio.
- With `gemini-2.5-flash`: ~**250 questions/day**.
- With `gemini-2.5-flash-lite`: ~**1,000 questions/day**.
- The model is configurable via `LLM_MODEL`, so you can downgrade instantly if rate-limited.

**Volume estimate**: a ~30-page rulebook ≈ 150–300 chunks ≈ 150–300 vectors of dimension 768. Dozens of games stay well under Qdrant's free limit.

---

### Next step

Once this plan is validated, I can generate the code skeleton (`src/` modules, `ingest.py`, `app.py`) aligned with this June 2026 stack — in English, with French-only Q&A.

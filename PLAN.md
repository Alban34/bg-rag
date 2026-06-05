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
10. [V2 — Vision (ingestion + card reader)](#10-v2--vision-ingestion--card-reader)

---

## 1. Architecture Overview

The system has two flows: an **offline (ingestion)** flow, run once per game added, and an **online (question/answer)** flow, run on every question.

```mermaid
flowchart TB
    subgraph Offline["Ingestion (offline, once per game)"]
        PDF[Rulebook PDF, EN] --> EX[Text extraction<br/>Docling: native + OCR]
        EX --> CH[Chunking<br/>+ game metadata]
        CH --> EMB1[Embeddings<br/>mistral-embed]
        EMB1 --> VDB[(Cloud vector store<br/>Qdrant)]
    end

    subgraph Online["Question / Answer (online)"]
        Q[French question + selected game] --> EMB2[Embed query]
        EMB2 --> SEARCH[Game-filtered<br/>vector search]
        VDB --> SEARCH
        SEARCH --> CTX[Top-k chunks]
        CTX --> LLM[Mistral Small<br/>French answer]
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
| **Embeddings** | **`mistral-embed`** (API) | EmbeddingGemma (local, free) | Strong multilingual model with good EN↔FR alignment; free tier |
| **Vector store** | **Qdrant Cloud** (free tier, 1 GB) | Pinecone free, pgvector | Payload filtering, persistent, generous free tier |
| **LLM (generation)** | **`mistral-small-latest`** (free tier) | `mistral-medium-latest`, `mistral-large-latest` | Fast, capable, generous free tier; model is configurable |
| **Mistral SDK** | **`mistralai`** | — | Official Python SDK |
| **UI** | Streamlit | Gradio | Selector + text field in a few lines; mobile-friendly |
| **Hosting** | Hugging Face Spaces (free) | Render free, local network | Native Streamlit support, public URL |
| **Config / secrets** | `python-dotenv` + env vars | — | Keeps API keys out of the code |

### LLM choice — free models (June 2026)

- **`mistral-small-latest`** — *recommended default*: fast, capable, excellent French, and covered by Mistral's generous free tier ("La Plateforme" free experimentation tier). Best balance of quality and quota for in-game use.
- **`mistral-medium-latest`**: stronger reasoning for subtle or ambiguous rules; use it if `mistral-small` ever misreads an edge case.
- **`mistral-large-latest`**: the most capable model; reserve for the hardest rule interpretations.

The model is set via the `LLM_MODEL` env var, so switching requires no code change. Start on `mistral-small-latest`; bump to a larger model only if needed.

Get a free key from [La Plateforme (console.mistral.ai)](https://console.mistral.ai/).

> **SDK gotcha**: `mistralai` is a **namespace package** with no root `__init__.py` — `from mistralai import Mistral` fails. Import the client directly: `from mistralai.client import Mistral`.

### Embeddings choice — `mistral-embed`

`mistral-embed` is Mistral's embedding model; it aligns English documents with French queries well and is served from the same API as the LLM (single provider, single key). It returns **1024-dimensional** vectors (set `EMBEDDING_DIM=1024` and the Qdrant collection accordingly). Unlike some providers it has **no `task_type` concept** — the same model embeds both documents and queries. Each query costs one embedding call (separate free-tier quota from generation).

> **Fully-free alternative**: Google's **EmbeddingGemma** (~300M, on-device, multilingual, Matryoshka) runs locally with no API quota. Switch to it if you want zero embedding-API usage or offline ingestion.

### Managed-RAG note

We deliberately keep a **custom Qdrant pipeline** for full control over chunking, per-game filtering, and persistence, and to stay vendor-portable (provider-agnostic: only `embeddings.py` and `llm.py` know about Mistral). If you later prefer a managed RAG offering you can swap retrieval out without touching the rest of the pipeline.

---

## 3. PDF Ingestion

Offline step, run via a CLI script (`ingest.py`) whenever a game is added.

### 3.1 Ingestion pipeline

```mermaid
flowchart LR
    A[PDF] --> B[Docling convert<br/>auto OCR for scanned pages]
    B --> C[Structured text<br/>Markdown + page refs]
    C --> D[Chunking]
    D --> E[Embeddings<br/>mistral-embed]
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
from qdrant_client.models import (
    Distance, VectorParams, PointStruct, PayloadSchemaType,
)

client = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY)

if not client.collection_exists("boardgames"):
    client.create_collection(
        collection_name="boardgames",
        vectors_config=VectorParams(size=1024, distance=Distance.COSINE),
    )
    # Filtering by game_id requires a payload index (Qdrant rejects the filter otherwise)
    client.create_payload_index(
        collection_name="boardgames",
        field_name="game_id",
        field_schema=PayloadSchemaType.KEYWORD,
    )

client.upsert(collection_name="boardgames", points=points)
```

> A single `boardgames` collection holds all games; isolation is done via the `game_id` filter. This is simpler than one collection per game and stays performant at the target scale.

---

## 4. RAG Pipeline (Retrieval + Generation)

Online step, triggered on every question.

### 4.1 Game-filtered retrieval

```python
from mistralai.client import Mistral
from qdrant_client.models import Filter, FieldCondition, MatchValue

mistral = Mistral(api_key=MISTRAL_API_KEY)

def embed_query(text: str) -> list[float]:
    resp = mistral.embeddings.create(model="mistral-embed", inputs=[text])
    return resp.data[0].embedding

def retrieve(question_fr: str, game_id: str, k: int = 5):
    return qdrant.query_points(
        collection_name="boardgames",
        query=embed_query(question_fr),
        query_filter=Filter(
            must=[FieldCondition(key="game_id", match=MatchValue(value=game_id))]
        ),
        limit=k,
    ).points
```

> **No task types**: `mistral-embed` uses the same model for documents and queries — there is no `RETRIEVAL_QUERY`/`RETRIEVAL_DOCUMENT` distinction. Just make sure ingestion and querying both use `mistral-embed`.
>
> **Qdrant 1.18+**: `client.search()` was removed — use `client.query_points(...).points`. Filtering on `game_id` requires the payload index created in `ensure_collection`.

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
    resp = mistral.chat.complete(
        model="mistral-small-latest",
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_prompt(question_fr, chunks)},
        ],
    )
    return resp.choices[0].message.content, chunks  # answer + sources (pages)
```

### 4.3 Source display

Return the list of pages/excerpts used alongside the answer, so the user can quickly verify in the rulebook when in doubt.

### 4.4 Latency optimizations ("answer in a few seconds")

- Reuse a single `Mistral` client and Qdrant client (singletons; no per-request re-init).
- `k = 4–6` chunks is enough; avoid overloading the context.
- Use a **small** model (`mistral-small-latest`) for low latency.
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
1. Create a Space. The SDK is driven by the YAML frontmatter in `README.md` (`sdk: streamlit`, `sdk_version`, `python_version`, `app_file: app.py`), so the picker choice at creation time does not matter \u2014 pushing the repo's README sets it to Streamlit.
2. Push the code (`app.py`, `requirements.txt`, `README.md` with frontmatter, `src/` modules) to the Space's git remote.
3. Add secrets under **Settings \u2192 Variables and secrets**: `MISTRAL_API_KEY`, `QDRANT_URL`, `QDRANT_API_KEY`.
4. The Space builds (installs `requirements.txt`) and exposes its URL. A **private** Space is free.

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
│   ├── embeddings.py           # mistral-embed wrapper
│   ├── vector_store.py         # Qdrant client: init, upsert, search, list_games
│   ├── llm.py                  # Mistral generation wrapper (mistralai)
│   └── rag.py                  # retrieve + build_prompt + answer
├── scripts/
│   └── ingest.py               # CLI to ingest one game
└── tests/
    ├── test_chunk.py
    └── test_rag.py
```

### 7.1 Dependencies — split runtime vs ingestion

The app deployed to HF Spaces only needs the lightweight runtime deps; the heavy ingestion libraries (Docling, LangChain) run locally only. So dependencies are split in two files.

`requirements.txt` (runtime — installed by the Space):

```text
qdrant-client
mistralai
streamlit
python-dotenv
```

`requirements-ingest.txt` (local ingestion — adds the heavy libs):

```text
-r requirements.txt
langchain
langchain-text-splitters
docling
```

> `src/vector_store.py` must not import `src/chunk.py` (which pulls LangChain) at runtime — `Chunk` is imported under a `TYPE_CHECKING` guard so the deployed Space never needs the ingestion libs.

### 7.2 Environment variables (`.env.example`)

```dotenv
MISTRAL_API_KEY=your_mistral_key
QDRANT_URL=https://xxxx.cloud.qdrant.io
QDRANT_API_KEY=your_qdrant_key
EMBEDDING_MODEL=mistral-embed
LLM_MODEL=mistral-small-latest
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
4. **Embeddings** (`embeddings.py`): `mistral-embed` (dim 1024, no task types).
5. **Vector store** (`vector_store.py`): create collection, upsert, filtered search, `list_games`.
6. **Ingestion CLI** (`ingest.py`): chain steps 2→5 on the first game.
7. **RAG** (`rag.py` + `llm.py`): filtered retrieval + French generation + sources.
8. **UI** (`app.py`): game selector + question + answer/sources display.
9. **Deployment**: HF Spaces + Qdrant Cloud, secrets, public test.
10. **Iterate**: add a 2nd game to validate multi-game; tune `chunk_size`/`k`/prompt.

---

## 9. Free-Tier Quotas and Limits

> ⚠️ Free-tier numbers fluctuate. Verify the exact values in the [Mistral console](https://console.mistral.ai/) once signed in. Values below are approximate as of June 2026.

Each question costs **2 calls**: one embedding (`mistral-embed`) + one generation (`mistral-small-latest`). Mistral's free "experimentation" tier is rate-limited mainly by requests-per-second/minute rather than a hard daily cap; in practice it is ample for in-game use.

| Service | Free tier | Notes |
|---|---|---|
| `mistral-small-latest` (generation) | Free experimentation tier | Rate-limited per minute; generous for interactive use |
| `mistral-embed` (embeddings) | Free experimentation tier | Same key/account as generation |
| **Qdrant Cloud** | Free cluster, 1 GB | ~1 GB of vectors (ample for dozens of rulebooks) |
| **Hugging Face Spaces** | Free CPU tier | Shared CPU/RAM; fine since embeddings are API-based |

**In practice:**
- `mistral-small-latest` is fast and the free tier comfortably covers a few dozen questions per game session.
- The model is configurable via `LLM_MODEL`, so you can switch to `mistral-medium-latest`/`mistral-large-latest` for harder rules, or back down if rate-limited.

**Volume estimate**: a ~30-page rulebook ≈ 150–300 chunks ≈ 150–300 vectors of dimension 1024. Dozens of games stay well under Qdrant's free limit.

---

### Next step

The plan, code skeleton (`src/` modules, `ingest.py`, `app.py`), ingestion, and deployment are implemented and live — see the roadmap above (all steps complete). The codebase is in English with French-only Q&A.

---

## 10. V2 — Vision (ingestion + card reader)

V2 brings the **vision model** (`pixtral-12b-latest`) into the project to handle
the games that plain OCR cannot: card-heavy rulebooks, where the rules are baked
into artwork and scattered across many small cards. It has two complementary
parts:

- **10.1 Vision-based ingestion** — *implemented*. Re-transcribe rulebook pages
  with Pixtral so the indexed text is clean. This improves **every** text Q&A on
  card-heavy games.
- **10.2 Card reader** — *implemented*. Photograph a single card in-game and get
  a French explanation grounded in the official rules.

### 10.1 Vision-based ingestion (implemented)

> **Goal**: replace flat OCR with a vision transcription so the vector store
> holds readable rules even for card-heavy games.

Plain OCR (Docling/RapidOCR) mangles card-heavy rulebooks (`Buidings`, `Troulle`,
stray card values mistaken for page numbers). The fix renders each page to an
image and asks Pixtral to transcribe it into clean, structured English.

```mermaid
flowchart LR
    PDF[Rulebook PDF] --> RENDER[Render each page<br/>PyMuPDF -> PNG]
    RENDER --> VLM[Pixtral transcription<br/>PAGE: n + clean text]
    VLM --> CHUNK[Chunk per page] --> QDR[(Qdrant index)]
```

- **Module**: `src/vision_extract.py` exposes `extract_pdf_vision(pdf_path,
  max_pages=None) -> list[PageText]`, a drop-in alternative to
  `src.extract.extract_pdf`.
- **Rendering**: PyMuPDF (`fitz`) rasterizes pages at ~144 DPI (zoom 2.0).
  PyMuPDF is ingestion-only (added to `requirements-ingest.txt`), not deployed.
- **Transcription**: each page image is sent to `VISION_MODEL`
  (`pixtral-12b-latest`, configurable via env). The model returns a robust
  delimiter format — `PAGE: <n or NONE>` then `---` then the transcription —
  which avoids the JSON-escaping fragility of multi-line strings. The model reads
  the **printed page number** directly from the page; if absent, we fall back to
  the physical page index.
- **Pipeline**: `scripts/ingest.py --vision` swaps the extractor; chunking,
  embedding and indexing are unchanged. Re-ingestion stays idempotent
  (`delete_game` + UUID ids).
- **Result on Moon Colony Bloodbath**: OCR produced bogus pages and garbled text;
  vision produced clean pages 1–12 and 39 well-formed chunks. The previously
  unanswerable "comment perd-on ?" is now answered correctly with a page-7
  citation.

**Trade-offs**: one vision call per page (slower, uses Mistral vision quota), so
`--vision` is opt-in — use it for card-heavy games; plain Docling OCR stays the
default for text-dense rulebooks where it already works.

### 10.2 Card reader (implemented)

> **Goal**: let a player photograph a game card with their phone and get a French
> explanation of how it works, grounded in that game's official rules.

This is a **multimodal** extension of the current text RAG. The vision model
(`pixtral-12b-latest`) looks at the photo while also receiving the game's indexed
rules as context, so it explains the card's icons and values **according to the
official rulebook**, not with a generic guess.

```mermaid
flowchart LR
    PHOTO[Card photo<br/>st.camera_input] --> OCR[Pixtral: transcribe card]
    OCR --> RET[Retrieve relevant<br/>rule chunks for the game]
    RAG[(Qdrant index,<br/>selected game)] --> RET
    PHOTO --> VLM[Pixtral: explain card]
    RET --> VLM
    VLM --> ANS[French explanation<br/>+ rulebook page citations]
```

- **Module**: `src/card_reader.py` exposes `explain_card(image_bytes, game_id,
  question_fr=None, mime=..., k=TOP_K) -> CardExplanation(text, sources,
  card_text)`. It (1) transcribes the card with Pixtral to build a retrieval
  query, (2) retrieves the most relevant rule chunks for the game, (3) asks
  Pixtral to explain the card in French while looking at the photo and citing the
  rulebook page(s). Two vision calls per explanation.
- **UI** (`app.py`): a second tab **"Explain a card"** with
  `st.camera_input` (opens the phone camera) and an `st.file_uploader` fallback,
  plus an optional French question field. The text Q&A tab is unchanged.
- **Deploy-safe**: `card_reader.py` imports only runtime deps (Qdrant, Mistral),
  not PyMuPDF/Docling, so the deployed app still works on the light requirements.

#### Known limitations

- Blurry / angled / glare-heavy photos degrade accuracy; a clear, flat shot works
  best.
- Highly game-specific iconography is decoded better when the relevant rules are
  retrieved and provided as context (hence the RAG combo).
- Vision calls cost more than text calls, but stay within the free tier for
  personal use.

### 10.3 Scope note

V2 **augments** V1; it does not replace the text Q&A. The text mode remains the
default; the card reader is an additional mode.



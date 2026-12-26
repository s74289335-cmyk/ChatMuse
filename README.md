# ChatMuse

**ChatMuse** is an anime-inspired FastAPI PDF chat app that answers questions grounded in an uploaded PDF using RAG (retrieval-augmented generation) and Groq. It includes a second AI agent that verifies every answer against the retrieved evidence, and works offline for embeddings by default.

![ChatMuse UI](docs/chatmuse-preview.svg)

## What it does

- Accepts a PDF document (`POST /upload`).
- Extracts text with page metadata (PyMuPDF).
- Splits text into overlapping word chunks.
- Generates 384-dimensional embeddings locally with the bundled `all-MiniLM-L6-v2` sentence-transformer (`models/`, no internet needed), with an automatic deterministic hashed fallback if the model files are absent.
- Stores chunk vectors in a persistent ChromaDB collection (per document).
- Retrieves candidate chunks for a question and selects the most relevant passages with a lightweight LLM pass.
- Generates an answer using Groq (qwen3.8-27b), constrained to retrieved document evidence.
- **Bonus (second AI agent):** runs an independent evidence-verification pass that checks whether the draft answer is supported by the retrieved excerpts. Unsupported drafts are rejected.
- Returns exactly `Information not found in the document.` when relevant/supporting evidence is unavailable.
- Exposes the functionality through FastAPI, with an anime-styled web UI at `/` and a live UI preview in `docs/chatmuse-preview.svg`.

## Architecture

`PDF -> text extraction -> chunking -> embeddings -> ChromaDB`  
`Question -> query embedding -> similarity retrieval -> passage selector -> answer agent -> verification agent -> response/abstention`

## Project structure

```text
app/
  main.py                 # FastAPI app / endpoints / UI
  config.py               # env-based settings
  schemas.py              # request/response models
  vectorstore.py          # ChromaDB storage + retrieval
  services/
    pdf_extractor.py      # PDF text extraction
    chunker.py            # word-window chunking with overlap
    embedding.py          # offline MiniLM embeddings (hashed fallback)
    llm.py                # answer generator + evidence verifier (bonus agent)
tests/
Dockerfile                # container image (Cloudflare/any container platform)
wrangler.toml             # Cloudflare Containers config
render.yaml               # optional Render deploy blueprint
```

## Requirements

- Python 3.11 recommended
- A Groq API key (`GROQ_API_KEY`)
- Internet access to the Groq API for answering (embeddings work fully offline by default)

## Local setup (macOS/Linux)

```bash
cd document-ai-chatbot

python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt

cp .env.example .env
# edit .env and set GROQ_API_KEY=...
```

Run the API:

```bash
uvicorn app.main:app --reload
```

Open:
- Web UI: http://127.0.0.1:8000
- Swagger docs: http://127.0.0.1:8000/docs
- Health: http://127.0.0.1:8000/health

## API usage

### 1) Upload a PDF

`POST /upload` (multipart form, field name: `file`)

```bash
curl -X POST "http://127.0.0.1:8000/upload" \
  -F "file=@/path/to/document.pdf"
```

Example response:

```json
{
  "document_id": "server-generated-uuid",
  "filename": "document.pdf",
  "pages": 12,
  "chunks": 31,
  "message": "PDF processed and indexed."
}
```

### 2) Ask a question

`POST /ask`

```bash
curl -X POST "http://127.0.0.1:8000/ask" \
  -H "Content-Type: application/json" \
  -d '{"document_id":"<document_id>","question":"What is this document about?"}'
```

Example response:

```json
{
  "answer": "The document describes ... [Page 2]",
  "supported": true,
  "verification": {
    "supported": true,
    "confidence": 0.95,
    "unsupported_claims": [],
    "contradictions": [],
    "reason": "Claims are directly supported by the cited excerpt.",
    "page_numbers": [2]
  },
  "sources": [
    {"page": 2, "chunk_id": "...", "relevance_distance": 0.21}
  ]
}
```

When the answer is not supported by the document, the API returns:

```json
{
  "answer": "Information not found in the document.",
  "supported": false,
  "verification": { "...": "..." },
  "sources": []
}
```

### Other endpoints

- `GET /health` – service health + LLM config status
- `GET /documents` – list uploaded/indexed documents (current running instance)
- `DELETE /documents/{document_id}` – delete indexed document data

## Environment variables

See `.env.example`:

- `GROQ_API_KEY` (required for answering)
- `GROQ_MODEL` (default: `qwen/qwen3.8-27b`)
- `EMBEDDING_BACKEND` (`auto` = bundled offline MiniLM with hashed fallback; `hashed` = deterministic hashed embeddings only)
- `LOCAL_MODEL_DIR` (path to the bundled MiniLM model, default `./models/all-MiniLM-L6-v2`)
- `CHROMA_PATH` / `UPLOAD_DIR` (storage paths)
- `CHUNK_SIZE_WORDS`, `CHUNK_OVERLAP_WORDS`, `TOP_K`, `MAX_COSINE_DISTANCE` (retrieval tuning)

## Deploy to Cloudflare (Containers)

This repo includes a `Dockerfile` and `wrangler.toml` for deployment via **Cloudflare Containers** (containerized FastAPI app). Cloudflare Workers alone cannot run this Python/ChromaDB/sentence-transformers stack directly, so the container deployment path is used.

Prerequisites:
- Cloudflare account with Containers access enabled
- Node.js/npm (for Wrangler)
- Docker (for local build/testing)

Steps:

```bash
# 1) Install/login Wrangler
npm install -g wrangler
wrangler login

# 2) Set the Groq API key as a secret
npx wrangler@latest secret put GROQ_API_KEY

# 3) Deploy (from the project root)
npx wrangler@latest deploy
```

After deploy, Wrangler prints the deployed URL. Verify:

```bash
curl https://<your-deployment>/health
```

Then open `https://<your-deployment>/docs` to upload a PDF and ask questions.

### Notes for Cloudflare/container deployment

- The bundled fp16 MiniLM model runs fully offline (no Hugging Face download at build or startup). Set `EMBEDDING_BACKEND=hashed` for a smaller image with deterministic hashed embeddings.
- Container filesystem storage is ephemeral unless you attach persistent storage. For production, use durable storage for uploads/Chroma metadata (or an external vector DB/object store).
- The in-memory document registry (`DOCUMENTS` dict) resets on restart; use a persistent metadata DB for production.
- For real production use: add auth, per-user isolation, rate limiting, file scanning, logging/monitoring, and tighter error handling.

### Local Docker run (same container)

```bash
docker build -t document-ai-chatbot .
docker run --rm -p 8080:8080 -e GROQ_API_KEY=your_key document-ai-chatbot
# open http://localhost:8080
```

## Optional: Deploy to Render

The included `render.yaml` supports a Render Blueprint deploy (with a persistent disk). Set `GROQ_API_KEY` in the Render service environment.

## Run tests

```bash
pytest -q
```

Note: the test suite imports project dependencies (FastAPI/pydantic/PyMuPDF). Run tests inside the project virtual environment after installing `requirements.txt`.

## Limitations

- Scanned/image-only PDFs are not supported (no OCR).
- Evidence verification uses a second LLM pass (probabilistic), not a formal proof.
- Retrieval threshold/chunking parameters should be tuned on an evaluation set for your domain.
- No authentication/multi-tenant isolation (demo scope).

## License

Add a license before publishing publicly.

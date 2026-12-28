# ChatMuse

[![License: MIT](https://img.shields.io/badge/License-MIT-white.svg)](LICENSE)
![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115-white)
![Public Good](https://img.shields.io/badge/Purpose-Social%20Good-white)

**Open-source AI companion for public-good documents.** ChatMuse helps students, families, NGOs, and community workers understand dense PDFs — welfare schemes, scholarships, housing policies, public notices, and institutional handbooks — using grounded retrieval-augmented generation (RAG) with Groq or a **100% free, private local LLM via Ollama**.

What makes ChatMuse different from a generic chatbot:

- **Grounded only in your PDF.** It answers strictly from retrieved document evidence — never outside knowledge.
- **Honest abstention.** When the document doesn't contain the answer, it returns exactly: `Information not found in the document.` — instead of guessing on things like eligibility, fees, or deadlines.
- **Second AI verifier agent.** Every draft answer is audited by an independent evidence-verification pass before it reaches the user. Unsupported drafts are discarded.
- **Black anime workspace.** A calm, monochrome anime interface (featuring **ChatMuse**, your document companion) designed for people, not just API calls.

![ChatMuse UI](docs/chatmuse-preview.svg)

---

## Social-good mission

Millions of people miss benefits, scholarships, or rights because official rules are written in pages of dense bureaucratic language. ChatMuse is built so a community worker, library, student group, or individual can point it at a policy PDF and ask plain questions like:

- *"Who is eligible?"*
- *"What documents are required?"*
- *"Are there any deadlines or fees?"*

And get answers that stick to the text — and clearly say so when the text doesn't say.

> **Responsible use:** ChatMuse explains what a document says; it does not provide legal, medical, or financial advice. Always verify life-changing decisions with official sources or a qualified professional.

## Features

- **PDF ingestion (`POST /upload`)**: page-wise extraction (PyMuPDF), header/footer cleanup, overlapping 300-word chunks (50-word overlap).
- **Offline embeddings by default**: bundled `all-MiniLM-L6-v2` model in `models/` — works offline, no Hugging Face download needed; deterministic hashed fallback and slim `hashed` mode available.
- **Vector search**: persistent ChromaDB collection per document (cosine distance).
- **Passage selection + grounded generation**: selects relevant passages on larger result sets and generates clean plain-text answers (no Markdown `**` clutter, no page-citation noise) with Groq or a local LLM.
- **Bonus — second AI agent**: `verify_answer()` audits every claim against retrieved excerpts and returns `supported`, `confidence`, `unsupported_claims`, `reason`. Only `supported: true` answers are shown.
- **Privacy controls**: one-click **Delete** in the UI (and `DELETE /documents/{id}`) permanently removes the uploaded PDF, vector collection, and registry entry.
- **Self-host privately or freely**: use Groq's free cloud tier **or** run fully offline with Ollama (`LLM_BASE_URL`) so sensitive documents never leave your machine.
- **API + UI**: FastAPI REST endpoints at `/upload`, `/ask`, `/health`, plus Swagger docs at `/docs` and the web UI at `/`.

## Architecture

```text
UPLOAD FLOW
PDF -> text extraction (PyMuPDF) -> chunking (300 words / 50 overlap)
    -> embeddings (offline MiniLM) -> ChromaDB (per-document collection)

ASK FLOW
Question -> embed question -> retrieve top-k from ChromaDB
         -> relevance gate -> passage selector (large result sets)
         -> Generator Agent (answer only from evidence)
         -> Verifier Agent (audit every claim against evidence)
         -> supported: clean answer (+ verified badge)
            not supported: "Information not found in the document."
```

## Project structure

```text
app/
  main.py                 # FastAPI app, endpoints, and the black anime web UI
  config.py               # environment-based settings
  schemas.py              # request/response models
  vectorstore.py          # ChromaDB storage, search, and deletion
  services/
    pdf_extractor.py      # PDF text extraction with header/footer cleanup
    chunker.py            # word-window chunking with overlap
    embedding.py          # offline MiniLM embeddings (hashed fallback)
    llm.py                # generator + verifier agents, Groq / local LLM client
tests/                    # pytest test suite
models/                   # bundled offline MiniLM model
docs/chatmuse-preview.svg # README UI preview (kept in sync with the UI)
Dockerfile                # full container image (offline MiniLM included)
Dockerfile.render         # slim image for Render Free (512 MB RAM, hashed embeddings)
render.yaml               # Render Blueprint (free plan, auto-deploy on push)
```

---

## Quickstart

Requirements: Python 3.11+, and either:
- A free **Groq API key** from <https://console.groq.com/keys>, **or**
- **Ollama** installed locally for free, private, offline LLM inference (<https://ollama.com>).

### Option A — Run with Groq (fast cloud LLM)

```bash
git clone https://github.com/s74289335-cmyk/ChatMuse.git
cd ChatMuse

python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env
# Edit .env and set GROQ_API_KEY=gsk_...
```

Start the server:

```bash
uvicorn app.main:app --reload
```

Open **http://127.0.0.1:8000**, upload a PDF, and start asking questions.

Want to try right away? Use the included synthetic sample `examples/sunrise_scholarship_scheme.pdf` (regenerate anytime with `python scripts/make_sample_pdf.py`) and ask:
- *Who is eligible for the Sunrise Community Scholarship?*
- *What documents are required?*
- *How much is the monthly travel allowance?* → returns `Information not found in the document.`

### Option B — Run 100% locally with Ollama (zero cost, maximum privacy)

Ideal for NGOs or individuals working with confidential documents — **no document text ever leaves your computer.**

```bash
# 1) Install Ollama from https://ollama.com, then pull a model:
ollama pull qwen2.5:7b

# 2) In the project's .env, set:
# GROQ_API_KEY=                  (can stay blank)
# LLM_BASE_URL=http://localhost:11434/v1
# GROQ_MODEL=qwen2.5:7b

# 3) Start ChatMuse as usual:
uvicorn app.main:app --reload
```

`/health` will report `"llm_backend": "local"`.

### Run with Docker

```bash
docker build -t chatmuse .
docker run --rm -p 8000:8000 -e GROQ_API_KEY=your_key chatmuse
# open http://localhost:8000
```

For Docker + local Ollama, pass `-e LLM_BASE_URL=http://host.docker.internal:11434/v1 -e GROQ_MODEL=qwen2.5:7b`.

---

## API usage

### Upload a PDF

```bash
curl -X POST "http://127.0.0.1:8000/upload" -F "file=@/path/to/policy.pdf"
```

```json
{
  "document_id": "server-generated-uuid",
  "filename": "policy.pdf",
  "pages": 12,
  "chunks": 31,
  "message": "PDF processed and indexed."
}
```

### Ask a question

```bash
curl -X POST "http://127.0.0.1:8000/ask" \
  -H "Content-Type: application/json" \
  -d '{"document_id":"<document_id>","question":"Who is eligible for this scheme?"}'
```

Supported answer:

```json
{
  "answer": "Eligibility is limited to ...",
  "supported": true,
  "verification": {
    "agent": "evidence_verifier",
    "supported": true,
    "confidence": 0.95,
    "reason": "Claims are directly supported by the retrieved excerpts."
  },
  "sources": [{"page": 2, "chunk_id": "...", "relevance_distance": 0.21}]
}
```

When unsupported by the document (exact abstention):

```json
{
  "answer": "Information not found in the document.",
  "supported": false,
  "verification": { "...": "..." },
  "sources": []
}
```

### Other endpoints

- `GET` / `HEAD` `/health` — service health, `llm_configured`, `llm_backend` (`groq` or `local`)
- `GET` `/documents` — list documents indexed on the current instance
- `DELETE` `/documents/{document_id}` — delete uploaded PDF, vector collection, and metadata
- `GET` `/docs` — Swagger UI

## Environment variables

| Variable | Default | Description |
|---|---|---|
| `GROQ_API_KEY` | — | Groq API key (required unless `LLM_BASE_URL` is set) |
| `GROQ_MODEL` | `qwen/qwen3.8-27b` | Groq model (e.g. `openai/gpt-oss-20b`) or local Ollama model name |
| `LLM_BASE_URL` | `""` | OpenAI-compatible endpoint for local LLMs (e.g. `http://localhost:11434/v1`) |
| `LLM_API_KEY` | `""` | Optional key for custom `LLM_BASE_URL` servers (defaults to dummy key for Ollama) |
| `EMBEDDING_BACKEND` | `auto` | `auto` = bundled offline MiniLM (hashed fallback); `hashed` = hashed vectors only |
| `CHUNK_SIZE_WORDS` / `CHUNK_OVERLAP_WORDS` | `300` / `50` | Chunking window and overlap |
| `TOP_K` | `12` | Candidate chunks retrieved per question |
| `SELECTED_CHUNK_LIMIT` | `6` | Max passages passed to generator after selection |
| `MAX_COSINE_DISTANCE` | `0.98` | Relevance gate (0.98 also suits `hashed` embeddings) |
| `MAX_UPLOAD_MB` | `20` | Max PDF size accepted |

## Free deployment on Render

`render.yaml` and `Dockerfile.render` deploy ChatMuse on **Render Free** (512 MB RAM) with automatic deploys from GitHub `main`:

1. Push this repository to your GitHub account.
2. In Render, click **New → Blueprint** and select your repository.
3. Set `GROQ_API_KEY` in the Render **Environment** tab (`GROQ_API_KEY` has `sync: false`, so dashboard edits are preserved).
4. Optional for UptimeRobot uptime monitoring: create an HTTP(s) monitor pointing to `https://<your-app>.onrender.com/health` every **5 minutes** (`GET` and `HEAD` both return 200). Note that Render Free sleeps after 15 minutes of inactivity, so cold starts can occasionally exceed a monitor's timeout.

**Note on free hosting storage:** Render Free's filesystem is ephemeral (resets on redeploy). Re-upload a PDF after a fresh deploy, or self-host locally with Ollama for persistent, private storage.

## Tests

```bash
pytest -q
```

## Privacy, limitations, and roadmap

- Scanned/image-only PDFs are **not** OCR-processed yet (see `CONTRIBUTING.md` for how to help add offline OCR).
- Multilingual queries and Indic-language embeddings are on the social-good roadmap — contributions welcome!
- Evidence verification uses a second LLM pass, which is probabilistic — it dramatically reduces hallucination but is not a formal proof.

## Community & license

- Contributing guide: [CONTRIBUTING.md](CONTRIBUTING.md)
- Code of conduct: [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md)
- Security & privacy policy: [SECURITY.md](SECURITY.md)
- License: [MIT](LICENSE) — free for personal, educational, nonprofit, and public-sector use.

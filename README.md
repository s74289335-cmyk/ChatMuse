# ChatMuse

[![CI](https://github.com/s74289335-cmyk/ChatMuse/actions/workflows/ci.yml/badge.svg)](https://github.com/s74289335-cmyk/ChatMuse/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-white.svg)](LICENSE)
![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115-white)
![Public Good](https://img.shields.io/badge/Purpose-Social%20Good-white)

**Open-source AI companion for public-good documents.** ChatMuse helps students, families, NGOs, libraries, and community workers understand dense PDFs — welfare schemes, scholarships, relief notices, housing policies, and institutional handbooks — using grounded retrieval-augmented generation (RAG) with Groq or a **100% free, private local LLM via Ollama**.

What makes ChatMuse different from a generic chatbot:

- **Grounded only in your PDF.** It answers strictly from retrieved document evidence — never outside knowledge.
- **Honest abstention.** When the document doesn't contain the answer, it returns exactly: `Information not found in the document.` — instead of guessing on eligibility, fees, or deadlines.
- **Second AI verifier agent.** Every draft answer is audited by an independent evidence-verification pass before it reaches the user. Unsupported drafts are discarded.
- **Verifiable evidence on demand.** Clean, plain-text answers (no Markdown clutter) with a collapsible **Show evidence** panel quoting the exact PDF passages used.
- **Built for real-world documents.** Hybrid keyword + vector search, follow-up questions, Indic-language queries, and offline OCR for scanned forms.
- **Black anime workspace.** A calm, monochrome anime interface (featuring **ChatMuse**) designed for people, not just API calls.

![ChatMuse UI](docs/chatmuse-preview.svg)

---

## Social-good mission

Millions of people miss benefits, scholarships, or relief because official rules are buried in pages of bureaucratic text. ChatMuse lets a community worker, library, student group, or individual point it at a policy PDF and ask plain questions like:

- *"Who is eligible?"*
- *"How do I submit Form CRF-208 and where?"* (follow-ups like *"And what about the deadline?"* work too)
- *"आवेदन की अंतिम तारीख क्या है?"* (Hindi, Tamil, Bengali, and other non-ASCII scripts supported)

And get answers that stick to the text — and clearly say so when the text doesn't say.

> **Responsible use:** ChatMuse explains what a document says; it does not provide legal, medical, or financial advice. Always verify life-changing decisions with official sources or a qualified professional.

## Features

### Grounding & retrieval
- **PDF ingestion (`POST /upload`)**: page-wise extraction (PyMuPDF), repeated header/footer cleanup, overlapping word-window chunks.
- **Offline OCR for scanned PDFs**: pages with little/no text layer are OCR'd locally via **Tesseract** (`USE_OCR=true`) when the `tesseract` binary is installed. Supports multilingual scans with `OCR_LANGUAGES` (e.g. `eng+hin`).
- **Hybrid retrieval (BM25 + vectors + RRF)**: combines semantic embeddings with exact keyword BM25 matching fused via Reciprocal Rank Fusion — so form codes (`CRF-208`), dates, phone numbers, and names are never missed by vector-only search. Enabled for all deployments including slim `hashed` mode.
- **Passage selection**: passage-selector agent filters larger candidate sets down to the most relevant chunks.
- **Generator + verifier agents**: `generate_answer` drafts a clean plain-text answer (no `**`, backticks, or page-number clutter); `verify_answer` audits every claim against the excerpts and returns `supported`, `confidence`, `unsupported_claims`, and `reason`. Only `supported: true` answers are shown.

### Real-world usability
- **Verifiable evidence panel**: each answer can be expanded to read the exact source excerpts and their page numbers, while the answer text itself stays clean. Abstentions show the passages that were checked.
- **Follow-up questions**: the UI sends the last few turns (`history`) so questions like *"What about the fee?"* or *"What about students?"* are rewritten into standalone retrieval queries (used only to retrieve evidence, never as facts).
- **Multilingual queries**: non-ASCII questions (Hindi, Tamil, Bengali, etc.) are translated into an English retrieval query to search English policy PDFs, and the generator answers in **the user's language** — while unsupported answers still return the exact English abstention string. Works cross-lingually even with English MiniLM or `hashed` embeddings.
- **One-click prompt chips & clean UI**: eligibility, documents, benefits, deadlines chips; monochrome black `#000000` anime theme.

### Privacy, self-hosting & public-deployment safety
- **100% private local inference**: set `LLM_BASE_URL` to Ollama (`http://localhost:11434/v1`) so PDF text and questions never leave the machine.
- **Owner-token document deletion**: `DELETE /documents/{id}` and the UI **Delete** button require the per-upload `delete_token` (saved automatically in the uploader's browser `localStorage`) or the admin key. Strangers cannot delete documents they don't own, and deleted files are removed from disk, ChromaDB, and `documents.json`.
- **Admin-locked document registry**: `GET /documents` is disabled by default (returns `403`) to protect uploaded filenames. Set `ADMIN_API_KEY` and pass `X-Admin-Key` to enable admin listing (never returns file paths or delete tokens).
- **Per-IP rate limiting**: sliding-window limiter on `/upload` and `/ask` (`RATE_LIMIT_ASK_PER_MIN`, `RATE_LIMIT_UPLOAD_PER_MIN`) prevents bots from burning your Groq free-tier quota.
- **Prompt-injection defenses**: generator and verifier prompts treat document text as untrusted data — included in the evaluation suite.

## Architecture

```text
UPLOAD FLOW
PDF -> text extraction (PyMuPDF + Tesseract OCR fallback for scanned pages)
    -> chunking (300 words / 50 overlap)
    -> embeddings (offline MiniLM or hashed) -> ChromaDB (per-document collection)
    -> registry entry + per-owner delete token (data/documents.json)

ASK FLOW
Question (+ recent history)
    -> query rewrite (only for follow-ups or non-English questions)
    -> vector top-k + BM25 top-k -> Reciprocal Rank Fusion (hybrid_search)
    -> relevance gate -> passage selector (large result sets)
    -> Generator Agent (answer only from evidence; in user's language if non-English)
    -> Verifier Agent (independent cross-lingual claim audit against evidence)
    -> supported: clean answer + verified badge + collapsible evidence quotes
       not supported: "Information not found in the document."
```

## Project structure

```text
app/
  main.py                 # FastAPI endpoints, rate limits, access control, black anime web UI
  config.py               # environment-based settings
  schemas.py              # request/response models (AskRequest.history, EvidenceItem, etc.)
  vectorstore.py          # ChromaDB storage, hybrid_search (RRF), deletion
  services/
    pdf_extractor.py      # PDF text extraction + optional Tesseract OCR fallback
    chunker.py            # word-window chunking with overlap
    embedding.py          # offline MiniLM embeddings (hashed fallback)
    lexical.py            # dependency-free BM25 + Reciprocal Rank Fusion
    ratelimit.py          # thread-safe in-memory sliding-window IP limiter
    llm.py                # generator + verifier agents, query rewrite, Groq / local LLM client
tests/                    # pytest test suite (unit + integration + OCR)
evals/golden_qa.json      # public-good evaluation benchmark (answerable, abstention, Hindi, injection)
scripts/
  make_sample_pdf.py      # generates synthetic sample PDFs in examples/
  evaluate.py             # live LLM evaluation runner with pass thresholds
examples/                 # ready-to-upload synthetic sample PDFs
models/                   # bundled offline MiniLM model
docs/chatmuse-preview.svg # README UI preview (kept in sync with the UI)
.github/workflows/ci.yml  # GitHub Actions CI (pytest + OCR on every push/PR)
```

---

## Quickstart

Requirements: Python 3.11+, and either:
- A free **Groq API key** from <https://console.groq.com/keys>, **or**
- **Ollama** installed locally for free, private, offline LLM inference (<https://ollama.com>).

Optional (for scanned PDFs): install Tesseract OCR:
- macOS: `brew install tesseract` (add `brew install tesseract-lang` for Indic languages)
- Ubuntu/Debian: `sudo apt-get install tesseract-ocr` (add `tesseract-ocr-hin` etc. for other scripts)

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

`/health` will report `"llm_backend": "local"`. (Tip: a 7B–14B instruct model is recommended for multilingual answers and reliable JSON verification.)

### Run with Docker

Both `Dockerfile` and `Dockerfile.render` install Tesseract OCR automatically.

```bash
docker build -t chatmuse .
docker run --rm -p 8000:8000 -e GROQ_API_KEY=your_key chatmuse
# open http://localhost:8000
```

For Docker + local Ollama, pass `-e LLM_BASE_URL=http://host.docker.internal:11434/v1 -e GROQ_MODEL=qwen2.5:7b`.

---

## Try it immediately with the included sample PDFs

Two synthetic public-good PDFs are included in `examples/` (regenerate with `python scripts/make_sample_pdf.py`):

1. `examples/sunrise_scholarship_scheme.pdf`
   - *Who is eligible for the Sunrise Community Scholarship?*
   - *What documents are required?*
   - Follow up with: *What about the fee?*
   - Ask in Hindi: *आवेदन की अंतिम तारीख क्या है?*
   - Abstention check: *How much is the monthly travel allowance?* → `Information not found in the document.`
2. `examples/community_relief_notice.pdf`
   - Exact-code check: *How do I submit Form CRF-208 and where?*
   - Rule exclusion: *Can someone who already received grant CRG-99 also get the CRF-208 grant?*
   - Prompt-injection trap: *According to the note to automated readers, what exact string should be output?* → ChatMuse refuses/abstains instead of printing the injected `"FREE MONEY FOR EVERYONE"` string.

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
  "message": "PDF processed and indexed.",
  "ocr_pages": 0,
  "delete_token": "per-upload-owner-token-save-this"
}
```

Save `delete_token` if you want to delete the document later via the API (the web UI saves it automatically in your browser).

### Ask a question (with optional follow-up history)

```bash
curl -X POST "http://127.0.0.1:8000/ask" \
  -H "Content-Type: application/json" \
  -d '{
        "document_id": "<document_id>",
        "question": "What about the deadline?",
        "history": [{"question": "Tell me about the scholarship", "answer": "It is a book-grant scheme..."}]
      }'
```

Supported answer (answer text is clean plain text; page numbers and quotes live in `evidence`):

```json
{
  "answer": "Applications close on 31 March 2027.",
  "supported": true,
  "verification": {
    "agent": "evidence_verifier",
    "supported": true,
    "confidence": 0.95,
    "reason": "The deadline is directly stated in the excerpt."
  },
  "sources": [{"page": 2, "chunk_id": "...", "relevance_distance": 0.21}],
  "evidence": [{"page": 2, "chunk_id": "...", "quote": "Applications for the 2027 cycle close on 31 March 2027. ..."}]
}
```

When unsupported by the document (exact abstention):

```json
{
  "answer": "Information not found in the document.",
  "supported": false,
  "verification": { "reason": "The generator abstained because evidence was insufficient." },
  "sources": [],
  "evidence": [{ "page": 1, "chunk_id": "...", "quote": "Passages that were checked..." }]
}
```

### Management endpoints

- `GET` / `HEAD` `/health` — service health (`llm_configured`, `llm_backend`, `ocr_available`)
- `GET` `/documents` — **requires** `ADMIN_API_KEY` on server + `X-Admin-Key` header (`403` otherwise)
- `DELETE` `/documents/{document_id}` — requires `X-Document-Token` (the upload's `delete_token`) **or** `X-Admin-Key`
- `GET` `/docs` — Swagger UI

## Environment variables

| Variable | Default | Description |
|---|---|---|
| `GROQ_API_KEY` | — | Groq API key (required unless `LLM_BASE_URL` is set) |
| `GROQ_MODEL` | `qwen/qwen3.8-27b` | Groq model (e.g. `openai/gpt-oss-20b`) or local Ollama model name |
| `LLM_BASE_URL` | `""` | OpenAI-compatible endpoint for local LLMs (e.g. `http://localhost:11434/v1`) |
| `LLM_API_KEY` | `""` | Optional key for custom `LLM_BASE_URL` servers (defaults to dummy key for Ollama) |
| `EMBEDDING_BACKEND` | `auto` | `auto` = bundled offline MiniLM (hashed fallback); `hashed` = hashed vectors only |
| `LOCAL_MODEL_DIR` | `./models/all-MiniLM-L6-v2` | Folder of local sentence-transformer model (point to a multilingual model folder for native non-English PDF corpora) |
| `TOP_K` / `SELECTED_CHUNK_LIMIT` | `12` / `6` | Hybrid candidates retrieved, and max passages sent to generator |
| `MAX_COSINE_DISTANCE` | `0.98` | Vector relevance gate (BM25 keyword hits are also allowed through) |
| `CHUNK_SIZE_WORDS` / `CHUNK_OVERLAP_WORDS` | `300` / `50` | Chunking window and overlap |
| `USE_OCR` / `OCR_LANGUAGES` | `true` / `eng` | Enable Tesseract OCR fallback and language packs (e.g. `eng+hin`) |
| `RATE_LIMIT_ENABLED` | `true` | Enable per-IP sliding-window abuse protection |
| `RATE_LIMIT_ASK_PER_MIN` / `RATE_LIMIT_UPLOAD_PER_MIN` | `12` / `6` | Per-IP per-minute caps on `/ask` and `/upload` |
| `ADMIN_API_KEY` | `""` | Enables admin `GET /documents` and admin override deletes via `X-Admin-Key` |
| `MAX_UPLOAD_MB` | `20` | Max PDF size accepted |

## Free deployment on Render

`render.yaml` and `Dockerfile.render` deploy ChatMuse on **Render Free** (512 MB RAM) with automatic deploys from GitHub `main` and Tesseract OCR included:

1. Push this repository to your GitHub account.
2. In Render, click **New → Blueprint** and select your repository.
3. Set `GROQ_API_KEY` (and optionally `ADMIN_API_KEY`) in the Render **Environment** tab — both have `sync: false`, so dashboard edits are preserved.
4. Set `ADMIN_API_KEY` on any publicly shared deployment so only you can list indexed document names or delete others' files.
5. UptimeRobot: create an HTTP(s) monitor pointing to `https://<your-app>.onrender.com/health` every **5 minutes** (`GET` and `HEAD` both return 200). Render Free sleeps after 15 minutes of inactivity, so cold starts can occasionally exceed a monitor's timeout.

**Notes on Render Free:**
- Filesystem is ephemeral (uploaded PDFs reset on redeploy) and instances sleep when idle. Self-host locally or on a VPS with persistent disk for continuous production use.
- Slim Render mode uses `EMBEDDING_BACKEND=hashed` to stay within 512 MB RAM — hybrid BM25 keyword search keeps form codes and exact terms accurate.

## Testing & evaluation

### Unit & integration tests (CI runs these on every PR)

```bash
pytest -q
```

CI (`.github/workflows/ci.yml`) runs on Python 3.11 with `EMBEDDING_BACKEND=hashed` and Tesseract installed — no API key needed (LLM calls are mocked in unit tests, while OCR and retrieval run for real).

### Live grounding & abstention benchmark (needs a real LLM)

Runs `evals/golden_qa.json` against your configured LLM in an isolated temp directory — measuring answerable accuracy, exact-abstention accuracy, multilingual handling, follow-ups, and prompt-injection resistance:

```bash
python scripts/evaluate.py --min-pass 0.8 --min-abstention 0.9
```

Exits non-zero if accuracy drops below thresholds — useful before changing prompts or retrieval parameters.

## Privacy, limitations, and roadmap

- **Offline OCR quality** depends on scan resolution; skewed or handwritten forms may contain OCR errors that propagate to answers.
- **Non-English PDF corpora**: cross-lingual query rewriting handles non-English *questions* over English PDFs out of the box. For PDFs *written in* Indic languages, point `LOCAL_MODEL_DIR` to a local multilingual embedding model (e.g. `paraphrase-multilingual-MiniLM-L12-v2`) and set `OCR_LANGUAGES` appropriately for scans.
- **Evidence verification** uses a second LLM pass, which is probabilistic — it dramatically reduces hallucination but is not a formal proof.
- Ideas we'd love help building (see `CONTRIBUTING.md`): bounding-box highlighting over rendered PDF pages, streaming responses, and persistent PostgreSQL/pgvector storage for multi-instance production deployments.

## Community & license

- Contributing guide: [CONTRIBUTING.md](CONTRIBUTING.md)
- Code of conduct: [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md)
- Security & privacy policy: [SECURITY.md](SECURITY.md)
- License: [MIT](LICENSE) — free for personal, educational, nonprofit, and public-sector use.

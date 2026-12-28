# Contributing to ChatMuse

Thank you for helping make public documents easier for everyone to understand. ChatMuse is open source (MIT) for public-good use — community centers, students, NGOs, libraries, and local governments can self-host it at no cost.

## Ground rules

1. **Grounding comes first.** Never weaken the rule that answers come only from retrieved document evidence. If evidence is missing, ChatMuse must return exactly `Information not found in the document.`
2. **Privacy matters.** Many users read sensitive documents (scholarships, ration cards, health schemes, housing). Features that help users run locally (Ollama) or delete their data cleanly are highly valued.
3. **Keep it free and self-hostable.** Default configs should work on free tiers or local hardware.

## Development setup

```bash
git clone https://github.com/s74289335-cmyk/ChatMuse.git
cd ChatMuse
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# Add GROQ_API_KEY, or configure LLM_BASE_URL for local Ollama inference
```

Run tests before opening a PR:

```bash
pytest -q
```

Run locally:

```bash
uvicorn app.main:app --reload
```

## Pull request workflow

1. Fork the repository and create a branch from `main` (`feat/...` or `fix/...`).
2. Keep each PR focused on one problem.
3. Add or update tests in `tests/` for behavior you change.
4. If you change UI copy or layout, update `docs/chatmuse-preview.svg` so the README preview matches the real interface.
5. Use plain-text answers without Markdown markers (`**`, backticks) or page-reference clutter — the UI renders plain text.

## Testing & benchmarks

- `pytest -q` runs offline unit/integration tests (CI uses `EMBEDDING_BACKEND=hashed` with `tesseract-ocr` installed — LLM calls are mocked).
- `python scripts/evaluate.py` runs `evals/golden_qa.json` against a real LLM (requires `GROQ_API_KEY` or `LLM_BASE_URL`) and checks answerable accuracy, exact abstention, Hindi queries, follow-ups, and prompt-injection resistance. **Always run `evaluate.py` after changing prompts, retrieval, or selection logic**, and include before/after numbers in your PR.

## Good first issues (high social impact)

- **Highlight-on-page viewer**: render PDF pages with PyMuPDF and highlight the bounding boxes of the quoted `evidence` passages so users can see the clause in context.
- **Streaming responses**: stream generator tokens (`text/event-stream`) while still running `verify_answer` before marking an answer "Verified".
- **Native non-English document corpora**: bundle or auto-load a multilingual embedding model (e.g. `paraphrase-multilingual-MiniLM-L12-v2`) for PDFs originally written in Hindi, Tamil, Bengali, etc., and expand `evals/golden_qa.json` with native-language PDF cases.
- **Indic OCR test matrix**: add CI coverage for `OCR_LANGUAGES=eng+hin` scans.
- **Persistent storage backend**: optional PostgreSQL / pgvector backend so multi-instance production deployments share uploaded documents.
- **Accessibility**: screen-reader labels, high-contrast audit, full keyboard navigation (including the evidence `<details>` panels).

## Reporting bugs

Open a GitHub Issue using the bug-report template. Include:
- LLM backend (`groq` model name or `LLM_BASE_URL` + Ollama model)
- Embedding backend (`auto` or `hashed`)
- Minimal steps to reproduce (a synthetic, non-personal PDF if possible — **never upload personal ID documents to public issues**)

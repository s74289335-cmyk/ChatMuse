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

## Good first issues (high social impact)

- **Offline OCR for scanned PDFs** (`app/services/pdf_extractor.py`): many government notices and ration cards are scans. Add an optional Tesseract path (`USE_OCR=true`) with clear fallback errors.
- **Multilingual support**: support Indic-language queries and embeddings (e.g. multilingual-e5 / BGE-m3) so citizens can ask in Hindi, Tamil, Bengali, etc. and get answers grounded in English or local-language PDFs.
- **Citation viewer**: optional side panel showing the retrieved excerpt for each answer so users can verify wording with their own eyes.
- **Evaluation suite**: curated small public-good PDF benchmarks (scholarship rules, ration eligibility, leave policies) with automated grounding/abstention accuracy tests.
- **Accessibility**: screen-reader labels, high-contrast audit, full keyboard navigation.

## Reporting bugs

Open a GitHub Issue using the bug-report template. Include:
- LLM backend (`groq` model name or `LLM_BASE_URL` + Ollama model)
- Embedding backend (`auto` or `hashed`)
- Minimal steps to reproduce (a synthetic, non-personal PDF if possible — **never upload personal ID documents to public issues**)

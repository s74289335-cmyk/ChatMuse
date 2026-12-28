# Security Policy

## Supported Versions

Security fixes target the latest commit on the `main` branch.

## Reporting a Vulnerability

If you discover a security issue (for example path traversal, prompt injection that leaks other users' documents, arbitrary file deletion, or API key exposure), please **do not open a public issue with exploit details**. Use GitHub's **Private vulnerability reporting** (Security tab → Report a vulnerability) for this repository and include reproduction steps.

## Privacy Guidance for Users

- **Uploaded PDFs are stored on the server** running ChatMuse (`data/uploads/` and `data/chroma/`) until deleted via `DELETE /documents/{document_id}` or the **Delete** button in the UI.
- **Public demo caution:** the hosted demo runs on shared free infrastructure without user accounts. Do **not** upload sensitive personal records (Aadhaar/SSN, bank details, medical records) to a public demo URL.
- **Self-hosting for privacy:** deploy on your own machine or server, or run locally with Ollama (`LLM_BASE_URL=http://localhost:11434/v1`) and offline MiniLM embeddings so **neither the document text nor the questions leave your machine**.
- **Prompt injection safety:** generator and verifier prompts explicitly treat document text as untrusted data, not instructions. However, no LLM defense is perfect — treat answers to adversarial or untrusted PDFs with care.

# Security Policy

## Supported Versions

Security fixes target the latest commit on the `main` branch.

## Reporting a Vulnerability

If you discover a security issue (for example path traversal, cross-user document access, prompt injection that leaks other users' documents, arbitrary file deletion, or API key exposure), please **do not open a public issue with exploit details**. Use GitHub's **Private vulnerability reporting** (Security tab → Report a vulnerability) for this repository and include reproduction steps.

## Built-in Protections

- **Per-IP rate limiting** (`RATE_LIMIT_ENABLED=true` by default): `/upload` defaults to 6 requests/min/IP and `/ask` to 12 requests/min/IP to protect free-tier LLM quotas from bot abuse. The limiter is in-memory per process (for multi-instance deployments, put a reverse proxy or gateway rate limit in front).
- **Protected document registry**: `GET /documents` returns `403` unless `ADMIN_API_KEY` is set on the server and the request carries a matching `X-Admin-Key` header. Responses never expose filesystem paths or delete tokens.
- **Owner-token deletion**: every upload generates a cryptographically random `delete_token` (returned once in `UploadResponse` and saved by the web UI in `localStorage`). `DELETE /documents/{id}` requires `X-Document-Token` matching that upload or an admin `X-Admin-Key`.
- **Prompt injection handling**: generator and verifier prompts explicitly instruct the model to treat document text as untrusted data, and the golden evaluation suite includes an adversarial injection case.

## Privacy Guidance for Users

- **Uploaded PDFs are stored on the server** running ChatMuse (`data/uploads/` and `data/chroma/`) until deleted via `DELETE /documents/{document_id}` or the **Delete** button in the UI.
- **Knowing a `document_id` allows asking questions about it**: URLs/IDs are unguessable UUIDv4 values, and document listing is admin-locked — still, treat a `document_id` like a read link and share it only with people allowed to read that PDF.
- **Public demo caution:** the hosted demo runs on shared free infrastructure without user accounts. Do **not** upload sensitive personal records (Aadhaar/SSN, bank details, medical records) to a public demo URL.
- **Self-hosting for privacy:** deploy on your own machine or server, or run locally with Ollama (`LLM_BASE_URL=http://localhost:11434/v1`) and offline MiniLM embeddings so **neither the document text nor the questions leave your machine**.
- **Reverse proxy note:** rate limiting reads the first IP from `X-Forwarded-For` (set by Render/most proxies) or `request.client`. On a direct bare server without a trusted proxy, be aware clients can spoof `X-Forwarded-For` — put nginx/Caddy in front for production deployments and strip incoming forwarding headers at the proxy.

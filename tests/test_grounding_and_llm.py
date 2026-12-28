import json

from fastapi.testclient import TestClient

import app.main as main
from app.services import llm
from app.config import settings


def test_clean_text_removes_markdown_and_page_refs():
    raw = "**Recurring Cast:**\n* **Kael Voss** (23) [Page 14].\n- Mira Sen (Page 15, 16)\n`code`"
    cleaned = llm._clean_text(raw)
    assert "**" not in cleaned and "`" not in cleaned
    assert "Page" not in cleaned
    assert "Kael Voss (23)." in cleaned
    assert "- Mira Sen" in cleaned


def test_parse_json_handles_code_fences():
    raw = '```json\n{"supported": true, "confidence": 0.9}\n```'
    data = llm._parse_json(raw)
    assert data["supported"] is True


def test_verifier_uses_all_chunks_when_no_page_citations(monkeypatch):
    captured = {}

    def fake_call(prompt, json_mode=False):
        captured["prompt"] = prompt
        return json.dumps({"supported": True, "confidence": 0.98, "reason": "Supported"})

    monkeypatch.setattr(llm, "_call", fake_call)
    chunks = [
        {"id": "c1", "page": 2, "text": "Alpha clause about scholarships."},
        {"id": "c2", "page": 7, "text": "Eligibility details on later page."},
    ]
    result = llm.verify_answer("Who is eligible?", "Scholarship eligibility is listed.", chunks)
    assert result["supported"] is True
    assert "Alpha clause about scholarships." in captured["prompt"]
    assert "Eligibility details on later page." in captured["prompt"]


def test_local_llm_mode_without_groq_key(monkeypatch):
    monkeypatch.setattr(settings, "groq_api_key", "")
    monkeypatch.setattr(settings, "llm_base_url", "http://localhost:11434/v1")
    assert llm.using_local_llm() is True
    client = llm._client()
    assert str(client.base_url).startswith("http://localhost:11434/v1")

    r = TestClient(main.app).get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["llm_configured"] is True
    assert body["llm_backend"] == "local"


def test_delete_document_removes_registry_and_saves(monkeypatch, tmp_path):
    doc_id = "test-doc-delete-123"
    pdf_path = tmp_path / f"{doc_id}.pdf"
    pdf_path.write_bytes(b"%PDF-1.4 test")
    registry = tmp_path / "documents.json"

    monkeypatch.setattr(main, "REGISTRY_PATH", registry)
    monkeypatch.setattr(main, "delete_document", lambda _id: None)
    monkeypatch.setattr(settings, "admin_api_key", "admin-secret")
    main.DOCUMENTS[doc_id] = {
        "filename": "t.pdf",
        "pages": 1,
        "chunks": 1,
        "path": str(pdf_path),
        "owner_token": "owner-secret",
    }
    main._save_documents()

    client = TestClient(main.app)
    try:
        # Someone else's delete attempt is rejected and leaves the file intact.
        denied = client.delete(f"/documents/{doc_id}")
        assert denied.status_code == 403
        assert pdf_path.exists()

        # Owner token (stored by the uploader's browser) succeeds and persists.
        r = client.delete(f"/documents/{doc_id}", headers={"X-Document-Token": "owner-secret"})
        assert r.status_code == 200 and r.json()["deleted"] is True
        assert not pdf_path.exists()
        assert doc_id not in main.DOCUMENTS
        assert doc_id not in json.loads(registry.read_text())
        assert client.delete(f"/documents/{doc_id}").status_code == 404
    finally:
        main.DOCUMENTS.pop(doc_id, None)

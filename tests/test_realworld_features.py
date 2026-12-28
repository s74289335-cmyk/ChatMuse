import json
from pathlib import Path

import fitz
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

import app.main as main
import app.vectorstore as vs
from app.config import settings
from app.services import llm, pdf_extractor
from app.services.lexical import bm25_scores, reciprocal_rank_fusion
from app.services.pdf_extractor import extract_pdf, ocr_available
from app.services.ratelimit import SlidingWindowLimiter


ROOT = Path(__file__).resolve().parent.parent


# ---------- Hybrid lexical + vector retrieval ----------

def test_bm25_matches_exact_form_codes():
    docs = [
        "General information about community scholarships and income certificates.",
        "Applicants must submit Form CRF-208 at Ward Office 14 before June.",
        "Library membership rules and book return timings.",
    ]
    scores = bm25_scores("CRF-208 Ward Office", docs)
    assert scores[1] == max(scores) and scores[1] > 0
    assert scores[0] == 0


def test_rrf_combines_rankings():
    fused = reciprocal_rank_fusion([["a", "b", "c"], ["b", "d", "a"]])
    assert fused[0][0] == "b"


def test_hybrid_search_finds_keyword_hit_missed_by_vectors(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "chroma_path", str(tmp_path / "chroma"))
    monkeypatch.setattr(settings, "embedding_backend", "hashed")
    monkeypatch.setattr(vs, "_client", None)
    doc_id = "11111111-2222-3333-4444-555555555555"
    try:
        chunks = [
            {"id": "c1", "page": 1, "text": "Application procedure and office timings for general public services."},
            {"id": "c2", "page": 2, "text": "Only holders of voucher code ZXQ-9917 qualify for the special fuel subsidy grant."},
            {"id": "c3", "page": 3, "text": "Complaint escalation matrix and grievance redressal contact officers."},
        ]
        vs.add_chunks(doc_id, chunks, [[1.0, 0.0]] + [[0.0, 1.0]] * 2)
        # Force vector query to strongly prefer c1 while BM25 matches ZXQ-9917 in c2.
        results = vs.hybrid_search(doc_id, "ZXQ-9917", [1.0, 0.0], top_k=3)
        ids = [r["id"] for r in results]
        assert "c2" in ids
        c2 = next(r for r in results if r["id"] == "c2")
        assert c2["lexical"] is True and c2["page"] == 2
    finally:
        monkeypatch.setattr(vs, "_client", None)


# ---------- Follow-ups & multilingual generation ----------

def test_retrieval_rewrite_skips_llm_for_plain_first_turn(monkeypatch):
    called = []
    monkeypatch.setattr(llm, "_call", lambda *a, **k: called.append(1) or "should not run")
    out = llm.prepare_retrieval_query("Who is eligible for the scholarship?", [])
    assert out == "Who is eligible for the scholarship?"
    assert called == []


def test_retrieval_rewrite_resolves_followup_and_translates(monkeypatch):
    prompts = []

    def fake_call(prompt, json_mode=False):
        prompts.append(prompt)
        return "Sunrise scholarship application deadline 2027"

    monkeypatch.setattr(llm, "_call", fake_call)
    hist = [{"question": "What is the Sunrise scholarship?", "answer": "A scholarship for first-generation students."}]
    out = llm.prepare_retrieval_query("आवेदन की अंतिम तारीख क्या है?", hist)
    assert out == "Sunrise scholarship application deadline 2027"
    assert "अंतिम तारीख" in prompts[0]
    assert "Sunrise scholarship" in prompts[0]


def test_multilingual_generation_prompt_keeps_exact_abstention(monkeypatch):
    captured = {}

    def fake_call(prompt, json_mode=False):
        captured["prompt"] = prompt
        return "**अंतिम तारीख** 31 March 2027 है [Page 2]"

    monkeypatch.setattr(llm, "_call", fake_call)
    chunks = [{"id": "c1", "page": 2, "text": "Applications close on 31 March 2027."}]
    answer = llm.generate_answer("आवेदन की अंतिम तारीख क्या है?", chunks)
    assert "SAME" in captured["prompt"] and "language and script" in captured["prompt"]
    assert llm.NOT_FOUND in captured["prompt"]
    assert "**" not in answer and "Page" not in answer


# ---------- Offline OCR ----------

def _make_scanned_pdf(path: Path) -> None:
    # Render text onto an image, then embed only the image (zero text layer).
    src = fitz.open()
    p = src.new_page(width=700, height=250)
    p.insert_text((40, 100), "Relief Grant Form CRF-208 Deadline 15 June", fontsize=26)
    pix = p.get_pixmap(dpi=150)
    png_bytes = pix.tobytes("png")
    src.close()

    doc = fitz.open()
    page = doc.new_page(width=700, height=250)
    page.insert_image(page.rect, stream=png_bytes)
    doc.save(str(path))
    doc.close()


@pytest.mark.skipif(not ocr_available(), reason="tesseract binary not installed")
def test_ocr_extracts_text_from_image_only_pdf(tmp_path):
    pdf_path = tmp_path / "scanned.pdf"
    _make_scanned_pdf(pdf_path)
    with fitz.open(pdf_path) as d:
        assert d[0].get_text("text").strip() == ""
    pages = extract_pdf(str(pdf_path))
    assert len(pages) == 1 and pages[0]["ocr"] is True
    assert "CRF" in pages[0]["text"] and "15 June" in pages[0]["text"]


def test_scanned_pdf_without_tesseract_gives_helpful_error(monkeypatch, tmp_path):
    pdf_path = tmp_path / "scanned.pdf"
    _make_scanned_pdf(pdf_path)
    monkeypatch.setattr(pdf_extractor, "ocr_available", lambda: False)
    monkeypatch.setattr(settings, "use_ocr", True)
    with pytest.raises(HTTPException) as exc:
        extract_pdf(str(pdf_path))
    assert exc.value.status_code == 422
    assert "Tesseract" in exc.value.detail


# ---------- Abuse prevention & privacy ----------

def test_sliding_window_limiter():
    lim = SlidingWindowLimiter()
    assert lim.allow("ip1", 2, 60)
    assert lim.allow("ip1", 2, 60)
    assert not lim.allow("ip1", 2, 60)
    assert lim.allow("ip2", 2, 60)


def test_ask_rate_limit_returns_429(monkeypatch):
    monkeypatch.setattr(settings, "rate_limit_enabled", True)
    monkeypatch.setattr(settings, "rate_limit_ask_per_min", 2)
    main.limiter.reset()
    client = TestClient(main.app)
    payload = {"document_id": "nonexistent-doc", "question": "test"}
    assert client.post("/ask", json=payload).status_code == 404
    assert client.post("/ask", json=payload).status_code == 404
    r = client.post("/ask", json=payload)
    assert r.status_code == 429
    main.limiter.reset()


def test_documents_listing_requires_admin_and_hides_secrets(monkeypatch):
    monkeypatch.setattr(settings, "admin_api_key", "")
    client = TestClient(main.app)
    assert client.get("/documents").status_code == 403

    doc_id = "private-doc-listing-test"
    main.DOCUMENTS[doc_id] = {
        "filename": "secret.pdf", "pages": 1, "chunks": 1,
        "path": "/tmp/secret.pdf", "owner_token": "tok-secret",
    }
    try:
        monkeypatch.setattr(settings, "admin_api_key", "top-secret")
        assert client.get("/documents").status_code == 403
        r = client.get("/documents", headers={"X-Admin-Key": "top-secret"})
        assert r.status_code == 200
        item = next(x for x in r.json() if x["document_id"] == doc_id)
        assert "owner_token" not in item and "path" not in item
        assert item["filename"] == "secret.pdf"
    finally:
        main.DOCUMENTS.pop(doc_id, None)


def test_ask_returns_evidence_quotes_and_accepts_history(monkeypatch):
    doc_id = "doc-evidence-pipeline"
    main.DOCUMENTS[doc_id] = {
        "filename": "policy.pdf", "pages": 3, "chunks": 1,
        "path": "/nonexistent/policy.pdf", "owner_token": "t",
    }
    monkeypatch.setattr(settings, "rate_limit_enabled", False)
    monkeypatch.setattr(main, "embed_query", lambda q: [1.0, 0.0])
    monkeypatch.setattr(
        main,
        "hybrid_search",
        lambda did, q, v, k: [{"id": "c1", "page": 3, "text": "Grant is 12,500 units for eligible wards.", "distance": 0.3, "lexical": True}],
    )
    seen_history = {}

    def fake_rewrite(q, h):
        seen_history["history"] = h
        return "relief grant amount"

    monkeypatch.setattr(main, "prepare_retrieval_query", fake_rewrite)
    monkeypatch.setattr(main, "generate_answer", lambda q, ch: "The grant is 12,500 units.")
    monkeypatch.setattr(main, "verify_answer", lambda q, a, ch: {"supported": True, "confidence": 0.95, "reason": "ok"})
    try:
        client = TestClient(main.app)
        r = client.post("/ask", json={
            "document_id": doc_id,
            "question": "How much is it?",
            "history": [{"question": "Tell me about the relief grant", "answer": "It is a flood relief grant."}],
        })
        assert r.status_code == 200
        body = r.json()
        assert body["supported"] is True
        assert body["evidence"][0]["page"] == 3
        assert "12,500" in body["evidence"][0]["quote"]
        assert seen_history["history"][0]["question"].startswith("Tell me about")
    finally:
        main.DOCUMENTS.pop(doc_id, None)


# ---------- Eval & sample assets integrity ----------

def test_eval_assets_exist_and_reference_valid_pdfs():
    suite = json.loads((ROOT / "evals" / "golden_qa.json").read_text())
    for rel in suite["documents"].values():
        assert (ROOT / rel).is_file(), f"Missing sample PDF: {rel}"
    assert len(suite["cases"]) >= 10
    ids = [c["id"] for c in suite["cases"]]
    assert len(ids) == len(set(ids))

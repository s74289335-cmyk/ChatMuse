import fitz
from app.services.pdf_extractor import extract_pdf

def test_extract_pdf_text(tmp_path):
    path = tmp_path / "sample.pdf"
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Evidence on page one.")
    doc.save(path)
    doc.close()
    pages = extract_pdf(str(path))
    assert pages[0]["page"] == 1
    assert "Evidence" in pages[0]["text"]

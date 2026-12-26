import fitz
from fastapi import HTTPException

def extract_pdf(path: str) -> list[dict]:
    pages = []
    try:
        with fitz.open(path) as doc:
            if doc.is_encrypted:
                raise HTTPException(422, "Password-protected PDFs are not supported.")
            for index, page in enumerate(doc):
                text = page.get_text("text").strip()
                if text:
                    pages.append({"page": index + 1, "text": text})
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(422, f"Could not read PDF: {exc}") from exc
    if not pages:
        raise HTTPException(422, "No selectable text found. This may be a scanned PDF; OCR is not included.")
    return pages

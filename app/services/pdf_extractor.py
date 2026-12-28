import io
import re
import shutil
from collections import Counter

import fitz
from fastapi import HTTPException
from app.config import settings


def ocr_available() -> bool:
    if not settings.use_ocr or not shutil.which("tesseract"):
        return False
    try:
        import pytesseract  # noqa: F401
        return True
    except ImportError:
        return False


def _ocr_page(page: "fitz.Page") -> str:
    import pytesseract
    from PIL import Image

    pix = page.get_pixmap(dpi=200)
    image = Image.open(io.BytesIO(pix.tobytes("png")))
    return pytesseract.image_to_string(image, lang=settings.ocr_languages).strip()


def _strip_repeated_headers(pages: list[dict]) -> None:
    """Drop running header/footer lines that repeat across 3+ pages."""
    counts: Counter = Counter()
    for item in pages:
        seen = set()
        for line in item["text"].splitlines():
            norm = re.sub(r"\bPage\s+\d+\b", "Page N", line.strip(), flags=re.I)
            if norm and (len(norm) < 140 or re.search(r"\bPage\s+N\b", norm, re.I)):
                seen.add(norm)
        counts.update(seen)
    repeated = {line for line, count in counts.items() if count >= 3}
    for item in pages:
        cleaned = []
        for line in item["text"].splitlines():
            norm = re.sub(r"\bPage\s+\d+\b", "Page N", line.strip(), flags=re.I)
            if (
                norm not in repeated
                and not re.fullmatch(r"Page\s+\d+", line.strip(), re.I)
                and len(line.strip()) > 1
            ):
                cleaned.append(line.strip())
        item["text"] = "\n".join(cleaned).strip() or item["text"]


def extract_pdf(path: str) -> list[dict]:
    pages = []
    image_only_pages = 0
    ocr_used = False
    try:
        with fitz.open(path) as doc:
            if doc.is_encrypted:
                raise HTTPException(422, "Password-protected PDFs are not supported.")
            can_ocr = ocr_available()
            for index, page in enumerate(doc):
                raw_text = page.get_text("text").strip()
                text = raw_text
                is_ocr = False
                if len(raw_text) < 20:
                    # Likely a scanned page (or sparse cover page): try offline OCR.
                    if can_ocr:
                        ocr_text = _ocr_page(page)
                        if len(ocr_text) > len(text):
                            text = ocr_text
                            is_ocr = True
                            ocr_used = True
                    elif not raw_text:
                        image_only_pages += 1
                if text:
                    pages.append({"page": index + 1, "text": text, "ocr": is_ocr})
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(422, f"Could not read PDF: {exc}") from exc
    if not pages:
        if image_only_pages or settings.use_ocr:
            raise HTTPException(
                422,
                "No selectable text found (this looks like a scanned PDF). "
                "For OCR support install Tesseract (e.g. 'brew install tesseract' or 'apt-get install tesseract-ocr'), "
                "then upload again. OCR_LANGUAGES can be set for non-English pages.",
            )
        raise HTTPException(422, "No selectable text found in this PDF.")
    if len(pages) >= 4:
        _strip_repeated_headers(pages)
    return pages

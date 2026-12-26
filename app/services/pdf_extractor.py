import re
from collections import Counter

import fitz
from fastapi import HTTPException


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
    if len(pages) >= 4:
        _strip_repeated_headers(pages)
    return pages

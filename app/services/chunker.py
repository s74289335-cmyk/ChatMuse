import re
from uuid import uuid4

def chunk_pages(pages: list[dict], chunk_size: int, overlap: int) -> list[dict]:
    if overlap >= chunk_size:
        raise ValueError("chunk overlap must be smaller than chunk size")
    chunks = []
    for item in pages:
        # Preserve sentence boundaries where possible; word windows bound chunk size.
        words = re.findall(r"\S+", item["text"])
        start = 0
        while start < len(words):
            end = min(start + chunk_size, len(words))
            body = " ".join(words[start:end]).strip()
            if body:
                chunks.append({
                    "id": str(uuid4()),
                    "text": body,
                    "page": item["page"],
                })
            if end == len(words):
                break
            start = end - overlap
    return chunks

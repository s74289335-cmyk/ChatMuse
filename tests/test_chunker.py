from app.services.chunker import chunk_pages

def test_chunk_overlap_and_page_metadata():
    pages = [{"page": 2, "text": " ".join(f"w{i}" for i in range(20))}]
    chunks = chunk_pages(pages, chunk_size=10, overlap=2)
    assert len(chunks) == 3
    assert all(c["page"] == 2 for c in chunks)
    assert chunks[0]["text"].split()[-2:] == chunks[1]["text"].split()[:2]

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class Turn(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    answer: str = Field(default="", max_length=8000)


class AskRequest(BaseModel):
    document_id: str = Field(min_length=1)
    question: str = Field(min_length=2, max_length=2000)
    # Optional recent turns for follow-up resolution (used only for retrieval).
    history: List[Turn] = Field(default_factory=list, max_length=6)


class Source(BaseModel):
    page: int
    chunk_id: str
    relevance_distance: float


class EvidenceItem(BaseModel):
    page: int
    chunk_id: str
    quote: str


class AskResponse(BaseModel):
    answer: str
    supported: bool
    verification: Optional[Dict[str, Any]] = None
    sources: List[Source] = []
    evidence: List[EvidenceItem] = []


class UploadResponse(BaseModel):
    document_id: str
    filename: str
    pages: int
    chunks: int
    message: str
    ocr_pages: int = 0
    delete_token: str = ""

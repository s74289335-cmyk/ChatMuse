from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

class AskRequest(BaseModel):
    document_id: str = Field(min_length=1)
    question: str = Field(min_length=3, max_length=2000)

class Source(BaseModel):
    page: int
    chunk_id: str
    relevance_distance: float

class AskResponse(BaseModel):
    answer: str
    supported: bool
    verification: Optional[Dict[str, Any]] = None
    sources: List[Source] = []

class UploadResponse(BaseModel):
    document_id: str
    filename: str
    pages: int
    chunks: int
    message: str

from openai import BaseModel
from pydantic import Field


class ChunkMetadata(BaseModel):
    document_id: str
    filename: str
    source: str
    page: int
    chunk_id: int
    section: str | None = None

class RetrievedChunk(BaseModel):
    text: str
    metadata: ChunkMetadata
    score: float | None = None

class Citation(BaseModel):
    source_index: int
    source_market: str
    filename: str
    page: int
    section: str | None = None
    chunk_id: int | None = None

class RagAnswer(BaseModel):
    question: str
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    chunks: list[RetrievedChunk] = Field(default_factory=list)
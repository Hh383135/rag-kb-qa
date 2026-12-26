"""请求与响应模型。"""

from pydantic import BaseModel, Field


class QuestionRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=500, description="用户问题")
    top_k: int | None = Field(None, ge=1, le=10, description="覆盖默认召回条数")


class Reference(BaseModel):
    doc_id: str
    doc_name: str
    chunk_index: int
    section: str = ""
    score: float = Field(..., description="相似度，0~1，越大越相关")
    snippet: str


class ChatResponse(BaseModel):
    answer: str
    references: list[Reference]
    refused: bool = False
    elapsed_ms: int = 0

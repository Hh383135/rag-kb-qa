"""问答接口：普通返回与 SSE 流式返回。"""

import json

from fastapi import APIRouter, Query
from fastapi.responses import StreamingResponse

from app.models import ChatResponse, QuestionRequest
from app.services import rag

router = APIRouter(prefix="/chat", tags=["问答"])


@router.post("", response_model=ChatResponse, summary="问答（非流式）")
def chat(body: QuestionRequest):
    return rag.answer(body.question, body.top_k)


def _sse(event: str, data: object) -> str:
    payload = json.dumps(data, ensure_ascii=False)
    return f"event: {event}\ndata: {payload}\n\n"


@router.get("/stream", summary="问答（SSE 流式）")
def chat_stream(
    q: str = Query(..., min_length=1, max_length=500),
    top_k: int | None = Query(None, ge=1, le=10),
):
    def generate():
        for event, data in rag.stream_answer(q, top_k):
            yield _sse(event, data)

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )

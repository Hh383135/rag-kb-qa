"""FastAPI 入口：健康检查 + 前端单页 + 文档与问答路由。"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from app.api import chat, documents
from app.config import BASE_DIR, settings

app = FastAPI(title="校园制度知识库问答系统", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://127.0.0.1:8001", "http://localhost:8001"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(documents.router)
app.include_router(chat.router)


@app.get("/health", summary="健康检查")
def health():
    return {
        "status": "ok",
        "mock_mode": settings.mock_mode,
        "chat_model": "mock" if settings.mock_mode else settings.chat_model,
        "embed_model": "mock" if settings.mock_mode else settings.embed_model,
        "top_k": settings.top_k,
        "chunk_size": settings.chunk_size,
    }


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(BASE_DIR / "web" / "index.html")


settings.ensure_dirs()

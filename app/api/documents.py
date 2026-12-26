"""文档接口：上传、列表、删除。"""

from fastapi import APIRouter, HTTPException, UploadFile
from fastapi.responses import FileResponse

from app.config import settings
from app.services import meta, store
from app.services.embedder import embed_texts
from app.services.loader import (
    SUPPORTED_SUFFIXES,
    UnsupportedFileType,
    content_doc_id,
    extract_text,
)
from app.services.splitter import split_document

router = APIRouter(prefix="/documents", tags=["文档管理"])

MAX_SIZE = 10 * 1024 * 1024


@router.post("/upload", summary="上传文档并入库")
async def upload(file: UploadFile):
    filename = file.filename or "unnamed"
    if not filename.lower().endswith(tuple(SUPPORTED_SUFFIXES)):
        raise HTTPException(400, f"仅支持 {', '.join(sorted(SUPPORTED_SUFFIXES))} 格式")

    raw = await file.read()
    if len(raw) > MAX_SIZE:
        raise HTTPException(400, "文件不能超过 10MB")

    try:
        text = extract_text(filename, raw)
    except UnsupportedFileType as exc:
        raise HTTPException(400, str(exc)) from exc
    except Exception as exc:  # PDF 损坏等
        raise HTTPException(400, f"文档解析失败：{exc}") from exc

    if not text.strip():
        raise HTTPException(400, "文档内容为空或无法提取文字（扫描版 PDF 需先 OCR）")

    doc_id = content_doc_id(text)
    existing = meta.get_doc(doc_id)
    if existing:
        return {
            "code": 0,
            "data": {
                "doc_id": doc_id,
                "doc_name": existing["doc_name"],
                "chunk_count": existing["chunk_count"],
                "duplicated": True,
            },
            "message": "该文档已存在，未重复入库",
        }

    chunks = split_document(text)
    if not chunks:
        raise HTTPException(400, "文档切块结果为空")

    vectors = embed_texts([c["text"] for c in chunks])
    store.add_chunks(
        doc_id,
        filename,
        [c["text"] for c in chunks],
        vectors,
        [c["section"] for c in chunks],
    )
    meta.add_doc(doc_id, filename, len(chunks), len(raw))
    (settings.raw_dir / f"{doc_id}{filename[filename.rfind('.'):]}").write_bytes(raw)

    return {
        "code": 0,
        "data": {
            "doc_id": doc_id,
            "doc_name": filename,
            "chunk_count": len(chunks),
            "sections": sorted({c["section"] for c in chunks if c["section"]}),
            "char_count": len(text),
            "duplicated": False,
        },
        "message": "上传成功",
    }


@router.get("", summary="文档列表")
def list_documents():
    docs = meta.list_docs()
    return {"code": 0, "data": {"total": len(docs), "items": docs}, "message": "ok"}


@router.get("/{doc_id}/raw", summary="预览或下载原始文档")
def raw_document(doc_id: str):
    doc = meta.get_doc(doc_id)
    if not doc:
        raise HTTPException(404, "文档不存在")
    paths = list(settings.raw_dir.glob(f"{doc_id}.*"))
    if not paths:
        raise HTTPException(404, "原始文件已丢失")
    media_types = {".pdf": "application/pdf", ".md": "text/plain", ".txt": "text/plain"}
    suffix = paths[0].suffix.lower()
    return FileResponse(
        paths[0],
        media_type=media_types.get(suffix, "application/octet-stream"),
        filename=doc["doc_name"],
        content_disposition_type="inline",
    )


@router.delete("/{doc_id}", summary="删除文档及其向量")
def delete_document(doc_id: str):
    removed = meta.remove_doc(doc_id)
    if not removed:
        raise HTTPException(404, "文档不存在")
    store.delete_doc(doc_id)
    for path in settings.raw_dir.glob(f"{doc_id}.*"):
        path.unlink(missing_ok=True)
    return {"code": 0, "data": {"doc_id": doc_id}, "message": "已删除"}

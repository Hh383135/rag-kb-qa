"""文档元信息：data/docs.json，记录文件与切块数。"""

import json
from datetime import datetime

from app.config import settings


def _read() -> list[dict]:
    if not settings.docs_meta_file.exists():
        return []
    try:
        return json.loads(settings.docs_meta_file.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return []


def _write(items: list[dict]) -> None:
    settings.docs_meta_file.parent.mkdir(parents=True, exist_ok=True)
    settings.docs_meta_file.write_text(
        json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def list_docs() -> list[dict]:
    return _read()


def get_doc(doc_id: str) -> dict | None:
    return next((d for d in _read() if d["doc_id"] == doc_id), None)


def add_doc(doc_id: str, doc_name: str, chunk_count: int, size: int) -> None:
    items = _read()
    items = [d for d in items if d["doc_id"] != doc_id]
    items.append(
        {
            "doc_id": doc_id,
            "doc_name": doc_name,
            "chunk_count": chunk_count,
            "size": size,
            "uploaded_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }
    )
    _write(items)


def remove_doc(doc_id: str) -> bool:
    items = _read()
    remaining = [d for d in items if d["doc_id"] != doc_id]
    if len(remaining) == len(items):
        return False
    _write(remaining)
    return True

"""向量库封装：Chroma 本地持久化，余弦距离转相似度分数。"""

from app.config import settings

COLLECTION = "kb_chunks"

_client = None
_collection = None


def _get_collection():
    global _client, _collection
    if _collection is None:
        import chromadb

        _client = chromadb.PersistentClient(path=str(settings.chroma_dir))
        _collection = _client.get_or_create_collection(
            name=COLLECTION,
            metadata={"hnsw:space": "cosine"},
        )
    return _collection


def add_chunks(
    doc_id: str,
    doc_name: str,
    chunks: list[str],
    vectors: list[list[float]],
    sections: list[str] | None = None,
) -> None:
    collection = _get_collection()
    collection.add(
        ids=[f"{doc_id}-{i}" for i in range(len(chunks))],
        embeddings=vectors,
        documents=chunks,
        metadatas=[
            {
                "doc_id": doc_id,
                "doc_name": doc_name,
                "chunk_index": i,
                "section": (sections[i] if sections else ""),
            }
            for i in range(len(chunks))
        ],
    )


def query(vector: list[float], top_k: int) -> list[dict]:
    collection = _get_collection()
    total = collection.count()
    if total == 0:
        return []

    result = collection.query(
        query_embeddings=[vector],
        n_results=min(top_k, total),
        include=["documents", "metadatas", "distances"],
    )

    items: list[dict] = []
    for doc, meta, distance in zip(
        result["documents"][0], result["metadatas"][0], result["distances"][0]
    ):
        # cosine 空间下 distance = 1 - 相似度
        score = max(0.0, min(1.0, 1.0 - float(distance)))
        items.append(
            {
                "doc_id": meta["doc_id"],
                "doc_name": meta["doc_name"],
                "chunk_index": int(meta["chunk_index"]),
                "section": meta.get("section", ""),
                "score": round(score, 4),
                "snippet": doc,
            }
        )
    return items


def delete_doc(doc_id: str) -> None:
    _get_collection().delete(where={"doc_id": doc_id})


def count() -> int:
    return _get_collection().count()

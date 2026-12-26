"""Embedding：真实模型走 OpenAI 兼容接口，Mock 模式用确定性哈希向量。"""

import hashlib
import math
import re

from openai import OpenAI

from app.config import settings

_TOKEN = re.compile(r"[\u4e00-\u9fa5]|[a-zA-Z0-9]+")

_client: OpenAI | None = None


def _get_client() -> OpenAI:
    global _client
    if _client is None:
        _client = OpenAI(base_url=settings.llm_base_url, api_key=settings.llm_api_key)
    return _client


def _mock_vector(text: str, dim: int) -> list[float]:
    """字符 + 二元组哈希到固定维度，归一化后可用余弦相似度做粗检索。"""
    vec = [0.0] * dim
    tokens = _TOKEN.findall(text)
    for token in tokens:
        vec[int(hashlib.md5(token.encode()).hexdigest(), 16) % dim] += 1.0
    for a, b in zip(tokens, tokens[1:]):
        bigram = a + b
        vec[int(hashlib.md5(bigram.encode()).hexdigest(), 16) % dim] += 0.5

    norm = math.sqrt(sum(v * v for v in vec))
    if norm == 0:
        return vec
    return [v / norm for v in vec]


def embed_texts(texts: list[str]) -> list[list[float]]:
    if settings.mock_mode:
        return [_mock_vector(t, settings.embed_dim) for t in texts]

    vectors: list[list[float]] = []
    batch = 10
    for i in range(0, len(texts), batch):
        resp = _get_client().embeddings.create(
            model=settings.embed_model,
            input=texts[i : i + batch],
        )
        vectors.extend(item.embedding for item in resp.data)
    return vectors


def embed_query(text: str) -> list[float]:
    return embed_texts([text])[0]

"""RAG 编排：检索 -> 阈值过滤 -> 组装 Prompt -> 生成（含流式）。"""

import time
from collections.abc import Iterator

from openai import OpenAI

from app.config import settings
from app.models import ChatResponse, Reference
from app.services import store
from app.services.embedder import embed_query

SYSTEM_PROMPT = (
    "你是校园制度问答助手。只能依据用户提供的【资料片段】回答，"
    "引用时在句末标注片段编号，如[1]。资料不足时直接说明"
    "「知识库中没有找到相关规定」，禁止编造条款、日期或流程。"
)

REFUSE_ANSWER = "知识库中没有找到与该问题相关的规定，无法回答。建议换个说法，或补充相关制度文件后再试。"

_client: OpenAI | None = None


def _get_client() -> OpenAI:
    global _client
    if _client is None:
        _client = OpenAI(base_url=settings.llm_base_url, api_key=settings.llm_api_key)
    return _client


def retrieve(
    question: str, top_k: int | None = None, threshold: float | None = None
) -> list[Reference]:
    top_k = top_k or settings.top_k
    limit = settings.effective_threshold if threshold is None else threshold
    hits = store.query(embed_query(question), top_k)
    return [Reference(**hit) for hit in hits if hit["score"] >= limit]


def _build_user_prompt(question: str, refs: list[Reference]) -> str:
    blocks: list[str] = []
    used = 0
    for index, ref in enumerate(refs, start=1):
        section = f"·{ref.section}" if ref.section else ""
        block = (
            f"[{index}] 《{ref.doc_name}》{section} 第{ref.chunk_index + 1}段："
            f"{ref.snippet}"
        )
        if used + len(block) > settings.max_context_chars:
            break
        blocks.append(block)
        used += len(block)

    return (
        "【资料片段】\n"
        + "\n\n".join(blocks)
        + f"\n\n【问题】\n{question}\n\n请依据上述片段回答，并标注引用编号。"
    )


def _mock_answer(refs: list[Reference]) -> str:
    """Mock 模式下的模板回答，用于无 Key 时跑通链路与评测。"""
    if not refs:
        return REFUSE_ANSWER
    top = refs[0]
    section = f"「{top.section}」" if top.section else f"第{top.chunk_index + 1}段"
    snippet = top.snippet.replace("\n", " ")
    if len(snippet) > 200:
        snippet = snippet[:200] + "…"
    return (
        f"根据《{top.doc_name}》{section}的规定 [1]：{snippet}\n\n"
        "（当前为 Mock 模式，配置模型 Key 后将由大模型组织回答）"
    )


def answer(question: str, top_k: int | None = None) -> ChatResponse:
    start = time.perf_counter()
    refs = retrieve(question, top_k)

    if not refs:
        return ChatResponse(
            answer=REFUSE_ANSWER,
            references=[],
            refused=True,
            elapsed_ms=int((time.perf_counter() - start) * 1000),
        )

    if settings.mock_mode:
        text = _mock_answer(refs)
    else:
        resp = _get_client().chat.completions.create(
            model=settings.chat_model,
            temperature=0.2,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": _build_user_prompt(question, refs)},
            ],
        )
        text = resp.choices[0].message.content or ""

    return ChatResponse(
        answer=text,
        references=refs,
        refused=False,
        elapsed_ms=int((time.perf_counter() - start) * 1000),
    )


def stream_answer(question: str, top_k: int | None = None) -> Iterator[tuple[str, object]]:
    """产出 (事件名, 数据) 序列：references -> token... -> done。"""
    refs = retrieve(question, top_k)

    if not refs:
        yield "references", [r.model_dump() for r in refs]
        yield "token", REFUSE_ANSWER
        yield "done", {"refused": True}
        return

    yield "references", [r.model_dump() for r in refs]

    if settings.mock_mode:
        for char in _mock_answer(refs):
            yield "token", char
    else:
        stream = _get_client().chat.completions.create(
            model=settings.chat_model,
            temperature=0.2,
            stream=True,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": _build_user_prompt(question, refs)},
            ],
        )
        for chunk in stream:
            delta = chunk.choices[0].delta.content
            if delta:
                yield "token", delta

    yield "done", {"refused": False}

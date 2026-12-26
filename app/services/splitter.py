"""文本切块：先按标题分节，再在节内按句子聚合，块间保留重叠。"""

import re

from app.config import settings

_SENTENCE_END = re.compile(r"(?<=[。！？!?；;])|\n+")

# 标题识别：Markdown 标题、第X章/节/条、中文序号、数字序号
_HEADING_PATTERNS = [
    re.compile(r"^#{1,6}\s*\S"),
    re.compile(r"^第[一二三四五六七八九十百零〇\d]{1,8}[章节部分]\s*"),
    re.compile(r"^[一二三四五六七八九十]{1,4}[、．.]\s*\S"),
]


def split_sentences(text: str) -> list[str]:
    parts = [p.strip() for p in _SENTENCE_END.split(text)]
    return [p for p in parts if p]


def _heading_title(line: str) -> str | None:
    if not any(p.match(line) for p in _HEADING_PATTERNS):
        return None
    title = line.lstrip("#").strip()
    return title or None


def iter_sections(text: str) -> list[tuple[str, str]]:
    """返回 [(标题, 正文)]；首个标题之前的内容标题为空串。"""
    sections: list[tuple[str, str]] = []
    title = ""
    body: list[str] = []

    for line in text.split("\n"):
        matched = _heading_title(line) if line else None
        if matched:
            if body:
                sections.append((title, "\n".join(body)))
                body = []
            title = matched
        else:
            body.append(line)

    if body:
        sections.append((title, "\n".join(body)))
    return sections


def split_text(
    text: str,
    chunk_size: int | None = None,
    overlap: int | None = None,
) -> list[str]:
    chunk_size = chunk_size or settings.chunk_size
    overlap = overlap or settings.chunk_overlap

    sentences = split_sentences(text)
    if not sentences:
        return []

    chunks: list[str] = []
    current: list[str] = []
    current_len = 0

    for sentence in sentences:
        # 单句超过块长时先按长度硬切
        while len(sentence) > chunk_size:
            if current:
                chunks.append("".join(current))
                current, current_len = [], 0
            chunks.append(sentence[:chunk_size])
            sentence = sentence[chunk_size:]

        if current_len + len(sentence) > chunk_size and current:
            chunks.append("".join(current))
            tail = "".join(current)[-overlap:] if overlap > 0 else ""
            current = [tail] if tail else []
            current_len = len(tail)

        current.append(sentence)
        current_len += len(sentence)

    if current:
        chunks.append("".join(current))

    return [c.strip() for c in chunks if c.strip()]


def split_document(
    text: str,
    chunk_size: int | None = None,
    overlap: int | None = None,
) -> list[dict]:
    """按标题分节后在节内切块，返回 [{text, section}]，避免跨章节混块。"""
    result: list[dict] = []
    for title, body in iter_sections(text):
        body = body.strip()
        if not body:
            continue
        for part in split_text(body, chunk_size, overlap):
            result.append(
                {
                    "text": f"{title}\n{part}" if title else part,
                    "section": title,
                }
            )
    return result

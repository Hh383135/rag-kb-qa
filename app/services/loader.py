"""文档解析与清洗：PDF / Markdown / TXT -> 纯文本。"""

import hashlib
import io
import re
from pathlib import Path

from pypdf import PdfReader

SUPPORTED_SUFFIXES = {".pdf", ".md", ".txt"}


class UnsupportedFileType(Exception):
    pass


def _decode(raw: bytes) -> str:
    """优先 UTF-8，失败退回 GBK（老文件常见），再失败忽略错误字符。"""
    for encoding in ("utf-8", "gbk"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="ignore")


def extract_text(filename: str, raw: bytes) -> str:
    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        raise UnsupportedFileType(f"仅支持 {', '.join(sorted(SUPPORTED_SUFFIXES))}")

    if suffix == ".pdf":
        reader = PdfReader(io.BytesIO(raw))
        pages = [(page.extract_text() or "") for page in reader.pages]
        text = "\n".join(pages)
    else:
        text = _decode(raw)

    return clean_text(text)


def clean_text(text: str) -> str:
    """统一换行、去掉纯页码行、压缩多余空行，保留标题行便于按节切块。"""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\u3000", " ").replace("\xa0", " ")

    lines: list[str] = []
    for line in text.split("\n"):
        line = line.strip()
        if re.fullmatch(r"[-—_=·\s]*\d{1,3}[-—_=·\s]*", line):
            continue  # 纯页码行
        lines.append(line)

    compact: list[str] = []
    blank = 0
    for line in lines:
        if line:
            compact.append(line)
            blank = 0
        else:
            blank += 1
            if blank == 1:
                compact.append("")

    return "\n".join(compact).strip()


def content_doc_id(text: str) -> str:
    """用内容哈希做文档 ID，天然实现重复上传去重。"""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]

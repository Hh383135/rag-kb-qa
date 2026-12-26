"""离线评测：直接调用检索与生成服务，统计召回与回答质量。

用法：
    .\\venv\\Scripts\\python.exe eval\\run_eval.py
    .\\venv\\Scripts\\python.exe eval\\run_eval.py --top-k 2
"""

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.services import rag  # noqa: E402


def normalize(text: str) -> str:
    """中文答案的空格/全角差异不应判错，比较前统一去空白。"""
    return re.sub(r"\s+", "", text)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--file", default=str(Path(__file__).parent / "questions.json"))
    args = parser.parse_args()

    questions = json.loads(Path(args.file).read_text(encoding="utf-8"))
    answerable = [q for q in questions if q["answerable"]]

    recall_hit = keyword_hit = answer_hit = 0
    refuse_ok = 0
    total_ms = 0

    print(f"{'ID':<4}{'召回':<6}{'片段命中':<10}{'回答命中':<10}{'拒答正确':<10}问题")
    for q in questions:
        result = rag.answer(q["question"], args.top_k)
        total_ms += result.elapsed_ms
        doc_names = [r.doc_name for r in result.references]
        snippets = "".join(r.snippet for r in result.references)

        if not q["answerable"]:
            ok = result.refused
            refuse_ok += int(ok)
            print(f"{q['id']:<4}{'-':<6}{'-':<10}{'-':<10}{'√' if ok else '×':<10}{q['question']}")
            continue

        r_ok = q["expected_doc"] in doc_names
        k_ok = normalize(q["expected_keyword"]) in normalize(snippets)
        a_ok = normalize(q["expected_keyword"]) in normalize(result.answer)
        recall_hit += int(r_ok)
        keyword_hit += int(k_ok)
        answer_hit += int(a_ok)
        print(
            f"{q['id']:<4}{'√' if r_ok else '×':<6}{'√' if k_ok else '×':<10}"
            f"{'√' if a_ok else '×':<10}{'-':<10}{q['question']}"
        )

    n = max(len(answerable), 1)
    unanswerable = [q for q in questions if not q["answerable"]]
    print("\n===== 评测汇总 =====")
    print(f"可答题数：{len(answerable)}，不可答题数：{len(unanswerable)}")
    print(f"召回命中率：{recall_hit}/{n} = {recall_hit / n:.1%}")
    print(f"片段关键词命中率：{keyword_hit}/{n} = {keyword_hit / n:.1%}")
    print(f"回答关键词命中率：{answer_hit}/{n} = {answer_hit / n:.1%}")
    if unanswerable:
        print(
            f"拒答准确率：{refuse_ok}/{len(unanswerable)} = "
            f"{refuse_ok / len(unanswerable):.1%}"
        )
    print(f"平均耗时：{total_ms / max(len(questions), 1):.0f} ms/题")


if __name__ == "__main__":
    main()

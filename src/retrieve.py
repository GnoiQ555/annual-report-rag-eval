"""检索：问题 → 向量 → 向量库里找最像的 top-k 个 chunk。

三件事：
1. BGE 要求查询加一句指令前缀（见 embed.QUERY_PREFIX）。
2. **元数据过滤**：问题里如果有年份（2023年）或公司名（招商银行），先把候选收窄到
   对应文档再算相似度。不加这层的话，问 2024 会召回 2023——向量对「差一个数字」几乎无感。
3. 过滤后如果一个候选都没有，退回全库检索（避免问句写得不规范时检索为空）。
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import RAW_DIR, TOP_K
from src.embed import get_embedder
from src.store import get_store

RE_YEAR = re.compile(r"(20\d\d)\s*年")
RE_YEAR_LOOSE = re.compile(r"(20\d\d)")

_store = None
_embedder = None
_company_map: dict[str, str] | None = None


def _get():
    global _store, _embedder
    if _store is None:
        _store = get_store()
    if _embedder is None:
        _embedder = get_embedder()
    return _store, _embedder


def _companies() -> dict[str, str]:
    """公司名 → 股票代码，从 data/raw 的文件名解析（600036_招商银行_2023年度报告.pdf）。"""
    global _company_map
    if _company_map is None:
        mapping: dict[str, str] = {}
        for p in RAW_DIR.glob("*.pdf"):
            m = re.match(r"(\d{6})_(.+?)_(20\d\d)", p.stem)
            if m:
                mapping[m.group(2)] = m.group(1)
        _company_map = mapping
    return _company_map


def parse_filter(question: str, docs: list[str]) -> set[str] | None:
    """从问题里认出「公司 + 年份」，返回允许检索的 doc_id 集合；认不出就返回 None。"""
    year = None
    m = RE_YEAR.search(question) or RE_YEAR_LOOSE.search(question)
    if m:
        year = m.group(1)

    code = None
    for name, c in _companies().items():
        if name in question:
            code = c
            break

    if not year and not code:
        return None

    allowed = set()
    for d in docs:
        d_code, _, d_year = d.partition("_")
        if year and d_year != year:
            continue
        if code and d_code != code:
            continue
        allowed.add(d)
    return allowed or None


def search(question: str, top_k: int = TOP_K) -> list[dict]:
    """返回 [{chunk_id, text, doc_id, file_name, page, section, score}]，score 越大越像。"""
    store, embedder = _get()
    allowed = parse_filter(question, store.doc_ids())
    vec = embedder.encode_queries([question])[0]
    hits = store.search(vec, top_k, allowed=allowed)
    if not hits and allowed:                      # 过滤太狠导致空结果，退回全库
        hits = store.search(vec, top_k)
    return hits


if __name__ == "__main__":
    q = sys.argv[1] if len(sys.argv) > 1 else "招商银行2023年营业收入同比增长多少？"
    store, _ = _get()
    flt = parse_filter(q, store.doc_ids())
    print(f"问题：{q}\n过滤条件：{sorted(flt) if flt else '无'}\n")
    for i, h in enumerate(search(q), start=1):
        print(f"{i}. [{h['score']:.3f}] {h['doc_id']} p{h['page']} {h['section']} :: {h['text'][:80]}")

"""表格块的读时修复：给缺少表头的续表补表头。

背景：PDF 里跨页的表格，表头只在第一页；下一页抽出来的表格块只有数据行。
模型拿到「其中：医疗保险费 | | 638.76 | 69,082.08 | ...」时不知道哪列是
「期初余额」、哪列是「本期增加」，容易把数值按错列解释。

这里不改向量、不重新切分，只在检索结果送给生成模型之前做一次轻量修复：
1. 如果表格块自带表头，跳过；
2. 如果缺表头，往前找同一文档、同一章节、列数相同的最近一张带表头的表；
3. 找到就在块前加一行表头说明；找不到就加一句「缺表头，别猜列名/单位」。

只在读的时候做，所以不需要重新算 5 万条向量（本机重算要 40 分钟）。
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import CHUNKS_PATH

RE_TABLE_ID = re.compile(r"_p(\d+)_t(\d+)(?:_(\d+))?$")
RE_DATE = re.compile(r"^(?:19|20)\d{2}[/-]\d{1,2}[/-]\d{1,2}$")
RE_DATE_CN = re.compile(r"^(?:19|20)\d{2}年\d{1,2}月\d{1,2}日$")
RE_NUMBER = re.compile(r"^\(?-?\d[\d,]*(?:\.\d+)?%?\)?$")
RE_DASH = re.compile(r"^[-—–]+$")

_cache: dict[str, str] | None = None


def is_table_chunk(chunk_id: str) -> bool:
    return bool(RE_TABLE_ID.search(chunk_id or ""))


def _row_cells(line: str) -> list[str]:
    return [c.strip() for c in line.strip().strip("|").split("|")]


def _nonempty(cells: list[str]) -> list[str]:
    return [c for c in cells if c]


def _header_names(text: str) -> list[str] | None:
    """识别 markdown 表格第一行是不是表头；是就返回非空列名。"""
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if len(lines) < 2:
        return None
    if not lines[0].lstrip().startswith("|") or "---" not in lines[1]:
        return None
    names = _nonempty(_row_cells(lines[0]))
    if not names:
        return None
    if any(len(c) > 50 for c in names):    # 一整行被挤成一个长串，多半是版式错乱
        return None
    # 第一行里只要出现日期/纯数字/金额/破折号，它就是数据行而不是表头。
    # 注意「2025年」不算纯数字——它常常就是表头（年份列）。
    if any(RE_DATE.match(c) or RE_DATE_CN.match(c) or RE_NUMBER.match(c) or RE_DASH.match(c) for c in names):
        return None
    return names


def _sort_key(c: dict) -> tuple:
    m = RE_TABLE_ID.search(c.get("chunk_id", ""))
    if not m:
        return (10**9, 10**9, 10**9)
    return (int(m.group(1)), int(m.group(2)), int(m.group(3) or 1))


def _build_map() -> dict[str, str]:
    if not CHUNKS_PATH.exists():
        return {}
    tables_by_doc: dict[str, list[dict]] = {}
    with CHUNKS_PATH.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            c = json.loads(line)
            if is_table_chunk(c.get("chunk_id", "")):
                tables_by_doc.setdefault(c.get("doc_id", ""), []).append(c)

    prefixes: dict[str, str] = {}
    for doc, chunks in tables_by_doc.items():
        chunks.sort(key=_sort_key)
        for i, c in enumerate(chunks):
            names = _header_names(c.get("text", ""))
            if names:
                continue

            # 找最近一张同章节、列数能对上的表头（最多往前看 3 张表）
            matched = None
            for j in range(i - 1, max(-1, i - 4), -1):
                prev = chunks[j]
                prev_names = _header_names(prev.get("text", ""))
                if not prev_names:
                    continue
                prev_sec = (prev.get("section") or "").strip()
                cur_sec = (c.get("section") or "").strip()
                if prev_sec and cur_sec and prev_sec != cur_sec:
                    continue
                # 当前块第一条数据行的非空单元格数，要和表头列数一致
                lines = [ln for ln in c.get("text", "").splitlines() if ln.strip()]
                curr_cols = _nonempty(_row_cells(lines[0])) if lines else []
                if len(curr_cols) == len(prev_names):
                    matched = prev_names
                    break
            if matched:
                prefixes[c["chunk_id"]] = (
                    "【表格补全】本块是上一页表格的续表，表头为："
                    + " | ".join(matched)
                    + "（每行按非空列顺序对应）。\n"
                )
            else:
                prefixes[c["chunk_id"]] = (
                    "【注意】本块是表格片段，缺少表头，列含义不确定；"
                    "不要猜测列名或单位，只按原文引用数值。\n"
                )
    return prefixes


def table_prefix(chunk_id: str) -> str:
    global _cache
    if _cache is None:
        _cache = _build_map()
    return _cache.get(chunk_id, "")


def enrich_hits(hits: list[dict]) -> list[dict]:
    """给命中结果里的表格片段补表头/缺表头提示（不改变 chunk_id 和分数）。"""
    for h in hits:
        cid = h.get("chunk_id", "")
        if is_table_chunk(cid):
            prefix = table_prefix(cid)
            if prefix:
                h["text"] = prefix + (h.get("text") or "")
    return hits

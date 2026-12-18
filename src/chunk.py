"""切分：正文按 500 字滑窗切，表格单独成块（不和正文混切）。

输入  data/processed/merged/*.jsonl   （优先，含表格 markdown；没有就退回 deduped/）
输出  data/processed/chunks.jsonl

两类 chunk：
- 正文：{doc_id}_p{页码}_c{序号:03d}，500 字 / 重叠 50 字，尽量断在句号处
- 表格：{doc_id}_p{页码}_t{表号:02d}，整张表一个 chunk；超过上限就按行切，**每块都带表头**

为什么不把表格拼进正文：500 字窗口会把一张表从中间切断，列关系立刻作废。
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import (
    CHUNK_OVERLAP,
    CHUNK_REPORT,
    CHUNK_SIZE,
    CHUNKS_PATH,
    DEDUP_DIR,
    MERGED_DIR,
    MIN_CHUNK_CHARS,
    RAW_DIR,
    ensure_dirs,
)

RE_SECTION = re.compile(r"^(第[一二三四五六七八九十百]+节\s*.{0,30}|[一二三四五六七八九十]+、.{0,30})$")
BREAK_CHARS = "\n。！？；"
TABLE_MAX_CHARS = 900      # 单个表格块的上限
TABLE_MIN_CHARS = 30       # 比这短的表格块当碎片丢掉（如只剩一个百分比的空壳）
TABLE_MIN_ROWS = 2         # 表头之外的至少数据行


def _build_file_map() -> dict[str, str]:
    mapping: dict[str, str] = {}
    for p in RAW_DIR.glob("*.pdf"):
        m = re.match(r"(\d{6})_.*?_(20\d\d)", p.stem)
        if m:
            mapping[f"{m.group(1)}_{m.group(2)}"] = p.name
        else:
            mapping[p.stem] = p.name
    return mapping


def company_year_of(file_name: str) -> tuple[str, str]:
    """600036_招商银行_2023年度报告.pdf → ("招商银行", "2023")"""
    m = re.match(r"\d{6}_(.+?)_(20\d\d)", file_name)
    return (m.group(1), m.group(2)) if m else ("", "")


def _first_section(pages: list[dict]) -> str:
    for p in pages:
        for line in p["text"].split("\n"):
            m = RE_SECTION.match(line.strip())
            if m:
                return m.group(1).strip()[:40]
    return ""


def _split_text(text: str, size: int, overlap: int) -> list[str]:
    """把一页正文切成若干块；尽量断在句号/换行处，不硬切。"""
    text = text.strip()
    if len(text) <= size:
        return [text] if len(text) >= MIN_CHUNK_CHARS else []

    chunks, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            window = text[end : end + 80]
            cut = min((window.find(c) for c in BREAK_CHARS if window.find(c) >= 0), default=-1)
            if cut >= 0:
                end += cut + 1
        piece = text[start:end].strip()
        if len(piece) >= MIN_CHUNK_CHARS:
            chunks.append(piece)
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return chunks


def _split_table(markdown: str) -> list[str]:
    """表格块：不超上限就整块；超了按行切，但每块都重复表头（保证能自解释）。"""
    markdown = markdown.strip()
    if len(markdown) < TABLE_MIN_CHARS:
        return []
    if len(markdown) <= TABLE_MAX_CHARS:
        return [markdown]

    lines = markdown.split("\n")
    head = [ln for ln in lines[:2] if ln.strip()]     # 第一行可能是「表格标题：…」
    rest = lines[2:]
    if not head:
        return [markdown]

    out, cur = [], list(head)
    for line in rest:
        candidate = "\n".join(cur + [line])
        if len(candidate) > TABLE_MAX_CHARS and len(cur) > len(head):
            out.append("\n".join(cur))
            cur = list(head)
        cur.append(line)
    if len(cur) > len(head):
        out.append("\n".join(cur))
    return [p for p in out if len(p.strip()) >= TABLE_MIN_CHARS] or [markdown]


def build_chunks_for_doc(doc_id: str, pages: list[dict], file_name: str) -> list[dict]:
    section = _first_section(pages)
    company, year = company_year_of(file_name)
    base = f"{company}{year}年年度报告" if company else doc_id
    chunks: list[dict] = []

    for p in pages:
        page_no = p["page"]
        text = p["text"]

        for line in text.split("\n"):
            m = RE_SECTION.match(line.strip())
            if m:
                section = m.group(1).strip()[:40]
                break

        # 正文块
        for i, piece in enumerate(_split_text(text, CHUNK_SIZE, CHUNK_OVERLAP), start=1):
            chunks.append({
                "chunk_id": f"{doc_id}_p{page_no:03d}_c{i:03d}",
                "doc_id": doc_id,
                "file_name": file_name,
                "page": page_no,
                "section": section,
                "kind": "text",
                "context": f"{base} {section}".strip(),
                "text": piece,
                "char_len": len(piece),
                "hash": hashlib.sha1("".join(piece.split()).encode("utf-8")).hexdigest()[:16],
            })

        # 表格块
        for ti, md in enumerate(p.get("tables") or [], start=1):
            for j, piece in enumerate(_split_table(md), start=1):
                cid = f"{doc_id}_p{page_no:03d}_t{ti:02d}" + (f"_{j}" if j > 1 else "")
                chunks.append({
                    "chunk_id": cid,
                    "doc_id": doc_id,
                    "file_name": file_name,
                    "page": page_no,
                    "section": section,
                    "kind": "table",
                    "context": f"{base} {section} 表格".strip(),
                    "text": piece,
                    "char_len": len(piece),
                    "hash": hashlib.sha1("".join(piece.split()).encode("utf-8")).hexdigest()[:16],
                })
    return chunks


def run() -> dict:
    ensure_dirs()
    src = MERGED_DIR if MERGED_DIR.exists() and any(MERGED_DIR.glob("*.jsonl")) else DEDUP_DIR
    files = sorted(src.glob("*.jsonl"))
    if not files:
        print("[chunk] 没有输入文件，先跑 dedup（或 merge_tables）", flush=True)
        return {}

    file_map = _build_file_map()
    all_chunks: list[dict] = []
    t0 = time.time()
    for n, f in enumerate(files, start=1):
        pages = [json.loads(line) for line in f.read_text(encoding="utf-8").splitlines() if line]
        all_chunks.extend(build_chunks_for_doc(f.stem, pages, file_map.get(f.stem, f"{f.stem}.pdf")))
        if n % 10 == 0 or n == len(files):
            print(f"[chunk] {n}/{len(files)}，已切 {len(all_chunks)} 块", flush=True)

    # 跨文档去重（同一段声明文字会出现多次）
    seen: set[str] = set()
    unique = []
    for c in all_chunks:
        if c["hash"] in seen:
            continue
        seen.add(c["hash"])
        unique.append(c)

    with CHUNKS_PATH.open("w", encoding="utf-8") as out:
        for c in unique:
            out.write(json.dumps(c, ensure_ascii=False) + "\n")

    lens = [c["char_len"] for c in unique] or [0]
    n_text = sum(1 for c in unique if c["kind"] == "text")
    n_table = len(unique) - n_text
    report = {
        "source": str(src.name),
        "docs": len(files),
        "chunks": len(unique),
        "text_chunks": n_text,
        "table_chunks": n_table,
        "dropped_dup_chunks": len(all_chunks) - len(unique),
        "avg_chars": round(sum(lens) / len(lens), 1),
        "min_chars": min(lens),
        "max_chars": max(lens),
        "with_section": sum(1 for c in unique if c["section"]),
        "section_coverage": round(sum(1 for c in unique if c["section"]) / len(unique), 3) if unique else 0.0,
        "seconds": round(time.time() - t0, 1),
    }
    CHUNK_REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[chunk] 完成：{report['chunks']} 个 chunk（正文 {n_text} + 表格 {n_table}），"
          f"来自 {report['source']}/；丢掉重复 {report['dropped_dup_chunks']}；"
          f"平均 {report['avg_chars']} 字；有章节 {report['section_coverage']:.1%}", flush=True)
    return report


if __name__ == "__main__":
    run()

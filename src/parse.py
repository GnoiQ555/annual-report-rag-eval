"""PDF → 按页文本，写成 data/processed/text/{doc_id}.jsonl（一行一页）。

只做「取文字」这一件事，清洗放到 clean.py。
遇到扫描件（每页字数中位数很小）会在报告里标出来，不硬救。
"""
from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pymupdf  # PyMuPDF 的新名字；旧写法 import fitz 已废弃

from config import PARSE_REPORT, RAW_DIR, TEXT_DIR, ensure_dirs

SCAN_PAGE_CHARS = 50  # 每页字数的中位数低于这个值，判定为疑似扫描件


def doc_id_of(path: Path) -> str:
    """文件名 → doc_id，例如 600519_贵州茅台_2021年度报告.pdf → 600519_2021。"""
    m = re.match(r"(\d{6})_.*?_(20\d\d)", path.stem)
    if m:
        return f"{m.group(1)}_{m.group(2)}"
    return path.stem


def parse_one(path: Path) -> dict:
    """解析一份 PDF，返回统计信息；页面文本写到 TEXT_DIR。"""
    doc = pymupdf.open(path)
    doc_id = doc_id_of(path)
    pages = []
    for i, page in enumerate(doc, start=1):
        pages.append({"page": i, "text": page.get_text("text") or ""})
    doc.close()

    out = TEXT_DIR / f"{doc_id}.jsonl"
    with out.open("w", encoding="utf-8") as f:
        for p in pages:
            f.write(json.dumps({"page": p["page"], "text": p["text"]}, ensure_ascii=False) + "\n")

    lens = sorted(len(p["text"]) for p in pages) or [0]
    median = lens[len(lens) // 2]
    return {
        "doc_id": doc_id,
        "file_name": path.name,
        "pages": len(pages),
        "chars": sum(lens),
        "median_chars_per_page": median,
        "is_scan_like": median < SCAN_PAGE_CHARS,
    }


def run() -> list[dict]:
    ensure_dirs()
    pdfs = sorted(RAW_DIR.glob("*.pdf"))
    if not pdfs:
        print(f"[parse] {RAW_DIR} 里没有 PDF", flush=True)
        return []

    stats, t0 = [], time.time()
    for n, pdf in enumerate(pdfs, start=1):
        s = parse_one(pdf)
        stats.append(s)
        flag = "  <-- 疑似扫描件" if s["is_scan_like"] else ""
        print(
            f"[parse] {n:>2}/{len(pdfs)} {s['doc_id']:<10} "
            f"{s['pages']:>3}页 {s['chars']:>7}字 中位{s['median_chars_per_page']:>4}{flag}",
            flush=True,
        )

    PARSE_REPORT.write_text(
        json.dumps(
            {
                "docs": len(stats),
                "pages": sum(s["pages"] for s in stats),
                "chars": sum(s["chars"] for s in stats),
                "scan_like": [s["doc_id"] for s in stats if s["is_scan_like"]],
                "seconds": round(time.time() - t0, 1),
                "detail": stats,
            },
            ensure_ascii=False,
            indent=1,
        ),
        encoding="utf-8",
    )
    print(
        f"[parse] 完成：{len(stats)} 份 / {sum(s['pages'] for s in stats)} 页 / "
        f"{sum(s['chars'] for s in stats)} 字，耗时 {time.time() - t0:.1f}s",
        flush=True,
    )
    return stats


if __name__ == "__main__":
    run()

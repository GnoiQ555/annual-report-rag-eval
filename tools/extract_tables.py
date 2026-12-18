"""只做一件事：把 3 份 PDF 的表格抽出来，存成 JSON 看格式。"""
from pathlib import Path
import json
import pymupdf

BASE = Path(__file__).resolve().parent.parent
RAW = BASE / "data/raw"
OUT = BASE / "outputs/tables"
OUT.mkdir(parents=True, exist_ok=True)

PICKS = [("000333", "2023"), ("600036", "2023"), ("002594", "2022")]

for code, year in PICKS:
    pdf = next(RAW.glob(f"{code}_*_{year}年度报告.pdf"))
    doc = pymupdf.open(pdf)
    pages = []
    for page in doc:
        tabs = page.find_tables().tables
        if not tabs:
            continue
        pages.append({
            "page": page.number + 1,
            "tables": [
                {
                    "rows": t.row_count,
                    "cols": t.col_count,
                    "cells": [[("" if c is None else str(c)) for c in row] for row in t.extract()],
                }
                for t in tabs
            ],
        })
    doc.close()

    out = OUT / f"{code}_{year}.json"
    out.write_text(json.dumps(pages, ensure_ascii=False, indent=1), encoding="utf-8")
    n_tab = sum(len(p["tables"]) for p in pages)
    print(f"{pdf.stem}: {len(pages)} 页有表，共 {n_tab} 张 → outputs/tables/{out.name}")
    for p in pages[:5]:
        sizes = ", ".join(f"{t['rows']}行×{t['cols']}列" for t in p["tables"])
        print(f"    第{p['page']}页: {sizes}")
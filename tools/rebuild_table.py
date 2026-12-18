"""坐标重建表格：用词的 x/y 坐标自己拼行列，不依赖 PDF 里画没画竖线。

思路：
1. 用 find_tables() 只借它的 bbox（圈出表格区域），行列不用它；
2. 区域内取 get_text("words")，每个词有 (x0, y0, x1, y1)；
3. 按 y 中心聚成行，按 x 区间聚成列；
4. 每个词填进 (行, 列)，拼回二维表。

用法：
    python tools/rebuild_table.py <股票代码> <年份> <页码>     # 看单页效果
    python tools/rebuild_table.py 600036 2023 15
"""
from __future__ import annotations

import sys
from pathlib import Path

import pymupdf

BASE = Path(__file__).resolve().parent.parent
RAW = BASE / "data/raw"


def _cluster_rows(words: list, tol: float) -> list[list]:
    """按 y 中心聚成行。"""
    rows: list[dict] = []
    for w in sorted(words, key=lambda w: ((w[1] + w[3]) / 2, w[0])):
        yc = (w[1] + w[3]) / 2
        if rows and abs(rows[-1]["yc"] - yc) <= tol:
            rows[-1]["words"].append(w)
            rows[-1]["yc"] = (rows[-1]["yc"] + yc) / 2
        else:
            rows.append({"yc": yc, "words": [w]})
    return [sorted(r["words"], key=lambda w: w[0]) for r in rows]


def _cluster_cols(words: list, gap: float) -> list[tuple[float, float]]:
    """按 x 区间聚成列：重叠或间距小于 gap 的算同一列。"""
    spans = sorted((w[0], w[2]) for w in words)
    cols: list[list[float]] = []
    for x0, x1 in spans:
        if cols and x0 <= cols[-1][1] + gap:
            cols[-1][1] = max(cols[-1][1], x1)
        else:
            cols.append([x0, x1])
    return [(a, b) for a, b in cols]


def rebuild(bbox, words: list, row_tol: float, col_gap: float) -> list[list[str]]:
    """在 bbox 范围内重建表格。"""
    pad = 2.0
    inside = [
        w for w in words
        if w[0] >= bbox[0] - pad and w[2] <= bbox[2] + pad
        and w[1] >= bbox[1] - pad and w[3] <= bbox[3] + pad
    ]
    if not inside:
        return []
    rows = _cluster_rows(inside, row_tol)
    cols = _cluster_cols(inside, col_gap)
    grid: list[list[str]] = []
    for row_words in rows:
        cells = ["" for _ in cols]
        for w in row_words:
            xc = (w[0] + w[2]) / 2
            # 找中心落在哪一列
            best, best_d = 0, 1e9
            for ci, (a, b) in enumerate(cols):
                d = 0 if a <= xc <= b else min(abs(xc - a), abs(xc - b))
                if d < best_d:
                    best, best_d = ci, d
            cells[best] = (cells[best] + " " + w[4]).strip()
        if any(cells):
            grid.append(cells)
    return grid


def run(code: str, year: str, page_no: int) -> str:
    pdf = next(RAW.glob(f"{code}_*_{year}年度报告.pdf"))
    doc = pymupdf.open(pdf)
    page = doc[page_no - 1]
    words = page.get_text("words")
    heights = sorted(w[3] - w[1] for w in words)
    med_h = heights[len(heights) // 2] if heights else 10.0

    out = [f"# {pdf.stem} 第 {page_no} 页 · 坐标重建", ""]
    tabs = page.find_tables().tables
    out.append(f"find_tables 圈出 {len(tabs)} 个表格区域")
    for i, t in enumerate(tabs, 1):
        grid = rebuild(t.bbox, words, row_tol=med_h * 0.55, col_gap=med_h * 0.9)
        out.append(f"\n## 区域 {i} · bbox={tuple(round(v) for v in t.bbox)} · 重建 {len(grid)} 行 × {max((len(r) for r in grid), default=0)} 列")
        for r in grid:
            out.append(" | ".join(c.replace("\n", " ") for c in r))
    doc.close()
    return "\n".join(out)


if __name__ == "__main__":
    code, year, page_no = sys.argv[1], sys.argv[2], int(sys.argv[3])
    text = run(code, year, page_no)
    dest = BASE / "outputs" / f"rebuilt_{code}_{year}_p{page_no}.md"
    dest.write_text(text, encoding="utf-8")
    print(f"written {dest}")

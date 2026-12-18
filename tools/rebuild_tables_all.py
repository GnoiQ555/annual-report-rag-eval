"""全量重建（混合策略）：50 份 PDF → data/processed/tables/{doc_id}.jsonl

两种方法各有死穴，所以混合：
1. 默认用 find_tables() 的结构——有框线、合并表头的表它能对（如茅台股东表 8×8）；
2. 但它对「无竖线、只有横线」的财务表会塌成「一格塞 8 行」——这时改用坐标重建；
3. 坐标重建在有合并表头的表上会塌（8 列压成 3 列），所以绝不能无条件用它。

判定「find_tables 崩了」的三条信号（任一命中即改用坐标重建）：
- 某个单元格超过 80 字符（说明多行被塞进一格）
- 某个单元格里有 5 个以上换行（8 行数据挤一格 → 7 个换行）
- 某个单元格里有 4 段以上数字（"344,783 -1.64 331,253 …"）

输出一行一页：
{"page": 15, "tables": [{"method": "rebuild", "bbox": [...], "rows": 20, "cols": 5, "frag_rows": 0, "grid": [[...]]}]}

用法：
    python tools/rebuild_tables_all.py                # 全部，已存在的跳过
    python tools/rebuild_tables_all.py --force        # 全部重跑
    python tools/rebuild_tables_all.py 600519 2024    # 只跑一份
"""
from __future__ import annotations

import json
import re
import sys
import time
import traceback
from pathlib import Path

import pymupdf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rebuild_table import rebuild  # noqa: E402  同目录

BASE = Path(__file__).resolve().parent.parent
RAW = BASE / "data/raw"
OUT = BASE / "data/processed/tables"
REPORT = BASE / "data/processed/table_rebuild_report.json"

ROW_TOL_K = 0.55
COL_GAP_K = 0.9
MAX_CELL_CHARS = 80
MAX_CELL_NEWLINES = 5
MAX_CELL_NUMBERS = 4
RE_DIGIT_RUN = re.compile(r"\d[\d,.\-%]*")


def doc_id_of(pdf: Path) -> str:
    m = re.match(r"(\d{6})_.*?_(20\d\d)", pdf.stem)
    return f"{m.group(1)}_{m.group(2)}" if m else pdf.stem


def looks_broken(grid: list[list[str]]) -> bool:
    """判断 find_tables 的结果是不是「一格塞多行」的塌陷状态。"""
    if not grid:
        return True
    for row in grid:
        for cell in row:
            if len(cell) > MAX_CELL_CHARS:
                return True
            if cell.count("\n") >= MAX_CELL_NEWLINES:
                return True
            if len(RE_DIGIT_RUN.findall(cell)) >= MAX_CELL_NUMBERS:
                return True
    return False


def clean_cell(c) -> str:
    return ("" if c is None else str(c)).strip()


def process_one(pdf: Path) -> dict:
    doc = pymupdf.open(pdf)
    lines: list[dict] = []
    n_ft, n_rb, n_empty = 0, 0, 0
    all_rows, frag_rows = 0, 0

    for page in doc:
        tabs = page.find_tables().tables
        if not tabs:
            continue
        words = page.get_text("words")
        heights = sorted(w[3] - w[1] for w in words)
        med_h = heights[len(heights) // 2] if heights else 10.0

        tables = []
        for t in tabs:
            ft_grid = [[clean_cell(c) for c in row] for row in t.extract()]
            if looks_broken(ft_grid) and words:
                grid = rebuild(t.bbox, words, row_tol=med_h * ROW_TOL_K, col_gap=med_h * COL_GAP_K)
                method = "rebuild"
                if not grid:                     # 坐标重建也没救回来，退回原样
                    grid, method = ft_grid, "find_tables_fallback"
            else:
                grid, method = ft_grid, "find_tables"

            if not grid:
                n_empty += 1
                continue
            frag = sum(1 for r in grid if len(r) > 1 and not any(c for c in r[1:]))
            tables.append({
                "method": method,
                "bbox": [round(v, 1) for v in t.bbox],
                "rows": len(grid),
                "cols": max((len(r) for r in grid), default=0),
                "frag_rows": frag,
                "grid": grid,
            })
            n_ft += method.startswith("find_tables")
            n_rb += method == "rebuild"
            all_rows += len(grid)
            frag_rows += frag

        if tables:
            lines.append({"page": page.number + 1, "tables": tables})

    doc.close()
    dest = OUT / f"{doc_id_of(pdf)}.jsonl"
    with dest.open("w", encoding="utf-8") as f:
        for rec in lines:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    return {
        "doc_id": doc_id_of(pdf),
        "pages_with_table": len(lines),
        "tables": n_ft + n_rb,
        "by_find_tables": n_ft,
        "by_rebuild": n_rb,
        "empty_tables": n_empty,
        "rows": all_rows,
        "frag_rows": frag_rows,
        "frag_ratio": round(frag_rows / all_rows, 3) if all_rows else 0.0,
    }


def main() -> int:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    force = "--force" in sys.argv
    OUT.mkdir(parents=True, exist_ok=True)

    if len(args) == 2:
        code, year = args
        pdfs = sorted(RAW.glob(f"{code}_*_{year}年度报告.pdf"))
    else:
        pdfs = sorted(RAW.glob("*.pdf"))

    results, failed = [], []
    t0 = time.time()
    for n, pdf in enumerate(pdfs, 1):
        doc_id = doc_id_of(pdf)
        dest = OUT / f"{doc_id}.jsonl"
        if dest.exists() and dest.stat().st_size > 0 and not force:
            print(f"[{n}/{len(pdfs)}] {doc_id} 已存在，跳过", flush=True)
            continue
        t1 = time.time()
        try:
            r = process_one(pdf)
            r["seconds"] = round(time.time() - t1, 1)
            results.append(r)
            print(f"[{n}/{len(pdfs)}] {doc_id}: {r['pages_with_table']} 页 / {r['tables']} 张 "
                  f"(find_tables {r['by_find_tables']} + 重建 {r['by_rebuild']}) / "
                  f"{r['rows']} 行 / 碎片 {r['frag_ratio']:.0%} / {r['seconds']}s", flush=True)
        except Exception as exc:  # noqa: BLE001
            failed.append({"doc_id": doc_id, "error": str(exc)})
            print(f"[{n}/{len(pdfs)}] {doc_id} 失败: {exc}", flush=True)
            traceback.print_exc()

    total_rows = sum(r["rows"] for r in results)
    summary = {
        "docs": len(results),
        "failed": failed,
        "pages_with_table": sum(r["pages_with_table"] for r in results),
        "tables": sum(r["tables"] for r in results),
        "by_find_tables": sum(r["by_find_tables"] for r in results),
        "by_rebuild": sum(r["by_rebuild"] for r in results),
        "rows": total_rows,
        "frag_rows": sum(r["frag_rows"] for r in results),
        "frag_ratio": round(sum(r["frag_rows"] for r in results) / max(total_rows, 1), 3),
        "seconds": round(time.time() - t0, 1),
        "detail": results,
    }
    REPORT.write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n完成 {len(results)} 份，失败 {len(failed)}；{summary['pages_with_table']} 页 / "
          f"{summary['tables']} 张（find_tables {summary['by_find_tables']} + 重建 {summary['by_rebuild']}）/ "
          f"{summary['rows']} 行 / 碎片 {summary['frag_ratio']:.0%} / {summary['seconds']}s", flush=True)
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())

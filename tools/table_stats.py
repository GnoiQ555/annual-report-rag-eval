from pathlib import Path
import json
import time
import pymupdf

BASE = Path(__file__).resolve().parent.parent   # tools/ 的上一级 = 项目根
RAW = BASE / "data/raw"
OUT = BASE / "outputs"
OUT.mkdir(exist_ok=True)

rows = []
t0 = time.time()
pdfs = sorted(RAW.glob("*.pdf"))
if not pdfs:
    raise SystemExit(f"没找到 PDF，检查这个目录：{RAW.resolve()}")

for n, pdf in enumerate(pdfs, 1):
    doc = pymupdf.open(pdf)
    page_with_table = 0
    n_tables = 0
    for page in doc:
        tabs = page.find_tables().tables
        if tabs:
            page_with_table += 1
            n_tables += len(tabs)
    total = len(doc)
    doc.close()
    rows.append({
        "doc_id": pdf.stem,
        "pages": total,
        "pages_with_table": page_with_table,
        "tables": n_tables,
    })
    print(f"[{n}/{len(pdfs)}] {pdf.stem}: {total} 页, "
          f"{page_with_table} 页有表 ({page_with_table/total:.0%}), {n_tables} 张表", flush=True)

total_pages = sum(r["pages"] for r in rows)
total_tbl_pages = sum(r["pages_with_table"] for r in rows)
total_tables = sum(r["tables"] for r in rows)

summary = {
    "docs": len(rows),
    "pages": total_pages,
    "pages_with_table": total_tbl_pages,
    "table_page_ratio": round(total_tbl_pages / total_pages, 4) if total_pages else 0,
    "tables": total_tables,
    "seconds": round(time.time() - t0, 1),
    "detail": rows,
}
(OUT / "table_stats.json").write_text(
    json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")

print("\n" + "=" * 50)
print(f"总页数 {total_pages}，有表页 {total_tbl_pages} "
      f"({summary['table_page_ratio']:.1%})，共 {total_tables} 张表，耗时 {summary['seconds']}s")
"""把清洗后的表格转成 markdown，跟页面文本合并成一个文件。

输入  data/processed/deduped/*.jsonl        （去重后的页面文本）
      data/processed/tables_clean/*.jsonl   （清洗后的表格）
输出  data/processed/merged/*.jsonl         一行一页：

{"page": 50, "text": "……正文……", "tables": ["| 股东名称 | 期末持股数量 |", "..."]}

为什么表格单独放一个字段、不直接拼进 text：
chunk 是按 500 字切的，把表格拼进正文会被切成两半、结构就废了。
所以这里的约定是——正文照旧切，**表格在 chunk 阶段单独成块**（见 src/chunk.py）。

用法：
    python tools/merge_tables.py
"""
from __future__ import annotations

import json
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
DEDUPED = BASE / "data/processed/deduped"
TABLES = BASE / "data/processed/tables_clean"
OUT = BASE / "data/processed/merged"
REPORT = BASE / "data/processed/merge_report.json"


def squash(text: str) -> str:
    """单元格内的换行/多空格压成一个空格（PDF 排版折行，不是真的换行）。"""
    return " ".join((text or "").split())


def to_markdown(grid: list[list[str]], title: str = "") -> str:
    rows = [[squash(c) for c in row] for row in grid]
    rows = [r for r in rows if any(c for c in r)]
    if not rows:
        return ""
    width = max(len(r) for r in rows)
    rows = [r + [""] * (width - len(r)) for r in rows]

    lines = []
    if title:
        lines.append(f"表格标题：{squash(title)}")
    lines += ["| " + " | ".join(rows[0]) + " |",
              "|" + "|".join(["---"] * width) + "|"]
    for r in rows[1:]:
        lines.append("| " + " | ".join(r) + " |")
    return "\n".join(lines)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    report = {"docs": 0, "pages": 0, "pages_with_tables": 0, "tables": 0,
              "markdown_chars": 0, "empty_markdown": 0, "detail": []}

    for f in sorted(DEDUPED.glob("*.jsonl")):
        doc_id = f.stem
        # 该文档每页的表格：page -> [markdown, ...]
        by_page: dict[int, list[str]] = {}
        tfile = TABLES / f.name
        if tfile.exists():
            for line in tfile.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                rec = json.loads(line)
                mds = []
                for t in rec.get("tables", []):
                    md = to_markdown(t.get("grid") or [], t.get("title") or "")
                    if md:
                        mds.append(md)
                    else:
                        report["empty_markdown"] += 1
                if mds:
                    by_page[rec["page"]] = mds
                    report["tables"] += len(mds)
                    report["markdown_chars"] += sum(len(m) for m in mds)

        pages_out, n_pages_with_tables = [], 0
        for line in f.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            page = json.loads(line)
            mds = by_page.get(page["page"], [])
            if mds:
                n_pages_with_tables += 1
            pages_out.append({"page": page["page"], "text": page["text"], "tables": mds})

        with (OUT / f.name).open("w", encoding="utf-8") as out:
            for rec in pages_out:
                out.write(json.dumps(rec, ensure_ascii=False) + "\n")

        report["docs"] += 1
        report["pages"] += len(pages_out)
        report["pages_with_tables"] += n_pages_with_tables
        report["detail"].append({"doc_id": doc_id, "pages": len(pages_out),
                                 "pages_with_tables": n_pages_with_tables,
                                 "tables": sum(len(v) for v in by_page.values())})
        print(f"{doc_id}: {len(pages_out)} 页，其中 {n_pages_with_tables} 页带表", flush=True)

    report["page_table_ratio"] = round(report["pages_with_tables"] / max(report["pages"], 1), 3)
    REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n完成 {report['docs']} 份：{report['pages']} 页，{report['pages_with_tables']} 页带表 "
          f"({report['page_table_ratio']:.0%})，共 {report['tables']} 张表，"
          f"markdown {report['markdown_chars']} 字符，空表 {report['empty_markdown']}", flush=True)


if __name__ == "__main__":
    main()

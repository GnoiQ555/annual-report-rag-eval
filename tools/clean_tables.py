"""表格清洗：合并折行碎片、去掉整行全空、修列错位、剥离表格标题。

输入  data/processed/tables/*.jsonl        （重建的原始结果，不动）
输出  data/processed/tables_clean/*.jsonl  （清洗后，多 clean_stats / title 字段）

清洗顺序（顺序有讲究）：
1. **剥离表格标题**：首行只有 1 个非空格、且第 2 行是「多列且不含数字」的表头 → 首行是标题
   （茅台「前十名股东持股情况…」 会被剥出来；招行「经营业绩」只有 4 个字，不满足，留在原地）
2. **合并折行碎片**：整行只有一个非空格、且无数字
   - 碎片以「的」结尾 → 它是**下一行**标签的前缀，挂起等下一行（招行「扣非…股东的」+「基本每股收益」）
   - 否则并到上一行（括号没闭合、或文字长度 > 12）
3. **修列错位**：首列非空率 < 40% 而第 2 列 > 60% → 首列并入第 2 列（宁德利润表）
   末尾整列全空 → 删掉

用法：
    python tools/clean_tables.py
"""
from __future__ import annotations

import json
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
SRC = BASE / "data/processed/tables"
DST = BASE / "data/processed/tables_clean"
REPORT = BASE / "data/processed/table_clean_report.json"

MIN_FRAGMENT_LEN = 12
FRAGMENT_TAILS = ("的", "、", "及", "和", "与")
PREFIX_TAILS = ("的",)          # 这些结尾的碎片属于下一行
SPARSE_FIRST_COL = 0.4
DENSE_SECOND_COL = 0.6


def is_blank_row(row: list[str]) -> bool:
    return not any((c or "").strip() for c in row)


def nonempty(row: list[str]) -> list[tuple[int, str]]:
    return [(i, (c or "").strip()) for i, c in enumerate(row) if (c or "").strip()]


def has_digit(text: str) -> bool:
    return any(ch.isdigit() for ch in text)


def _paren_open(text: str) -> bool:
    return (text.count("（") + text.count("(")) > (text.count("）") + text.count(")"))


def split_title(grid: list[list[str]]) -> tuple[str, list[list[str]]]:
    """首行是表格标题（而不是表头）时，把它剥出来单独保留。"""
    if len(grid) < 3:
        return "", grid
    first, second = nonempty(grid[0]), nonempty(grid[1])
    if len(first) != 1 or len(second) < 3:
        return "", grid
    text = first[0][1]
    second_has_digit = any(has_digit(c) for _, c in second)
    if len(text) > 6 and not second_has_digit:
        return text, grid[1:]
    return "", grid


def merge_fragments(grid: list[list[str]]) -> tuple[list[list[str]], dict]:
    out: list[list[str]] = []
    stats = {"blank_rows": 0, "merged_rows": 0, "kept_rows": 0,
             "kept_as_group_title": 0, "merged_to_next": 0}
    pending: tuple[int, str] | None = None

    for row in grid:
        if is_blank_row(row):
            stats["blank_rows"] += 1
            continue
        row = list(row)

        # 前面挂起的「下一行前缀」，先接到当前行
        if pending is not None:
            idx, text = pending
            if idx >= len(row):
                row.extend([""] * (idx + 1 - len(row)))
            row[idx] = (text + (row[idx] or "").strip()).strip()
            pending = None
            stats["merged_to_next"] += 1
            out.append(row)
            stats["kept_rows"] += 1
            continue

        cells = nonempty(row)
        if len(cells) == 1 and not has_digit(cells[0][1]):
            idx, text = cells[0]
            # 以「的」结尾 → 属于下一行
            if text.endswith(PREFIX_TAILS):
                pending = (idx, text)
                continue
            # 否则并到上一行
            if out:
                prev = out[-1]
                if idx >= len(prev):
                    prev.extend([""] * (idx + 1 - len(prev)))
                prev_text = (prev[idx] or "").strip()
                if prev_text and (_paren_open(prev_text)
                                  or len(text) > MIN_FRAGMENT_LEN
                                  or text.endswith(FRAGMENT_TAILS)):
                    prev[idx] = prev_text + text
                    stats["merged_rows"] += 1
                    continue
            stats["kept_as_group_title"] += 1

        out.append(row)
        stats["kept_rows"] += 1

    if pending is not None and out:      # 表尾还有挂起的前缀，并到最后一行
        idx, text = pending
        if idx < len(out[-1]):
            out[-1][idx] = (text + (out[-1][idx] or "")).strip()
            stats["merged_to_next"] += 1

    return out, stats


def fix_columns(grid: list[list[str]]) -> tuple[list[list[str]], dict]:
    """首列稀疏就并进第 2 列；末尾全空列删掉。"""
    stats = {"dropped_tail_cols": 0, "merged_first_col": 0}
    if not grid:
        return grid, stats
    width = max(len(r) for r in grid)
    grid = [list(r) + [""] * (width - len(r)) for r in grid]
    n = max(len(grid), 1)
    filled = [sum(1 for r in grid if r[i].strip()) / n for i in range(width)]

    while width > 1 and filled[width - 1] == 0:
        grid = [r[: width - 1] for r in grid]
        filled.pop()
        width -= 1
        stats["dropped_tail_cols"] += 1

    if width >= 2 and filled[0] < SPARSE_FIRST_COL and filled[1] > DENSE_SECOND_COL:
        for r in grid:
            if r[0].strip():
                r[1] = (r[0].strip() + r[1].strip())
        grid = [r[1:] for r in grid]
        stats["merged_first_col"] += 1

    return grid, stats


def main() -> None:
    DST.mkdir(parents=True, exist_ok=True)
    files = sorted(SRC.glob("*.jsonl"))
    report = {"docs": 0, "tables": 0, "rows_in": 0, "rows_out": 0, "titles": 0,
              "blank_rows": 0, "merged_rows": 0, "kept_as_group_title": 0,
              "merged_to_next": 0, "dropped_tail_cols": 0, "merged_first_col": 0, "detail": []}

    keys = ("blank_rows", "merged_rows", "kept_as_group_title",
            "merged_to_next", "dropped_tail_cols", "merged_first_col")

    for f in files:
        recs_out = []
        doc = {"doc_id": f.stem, "tables": 0, "rows_in": 0, "rows_out": 0, "titles": 0, **{k: 0 for k in keys}}

        for line in f.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            tables_out = []
            for t in rec.get("tables", []):
                grid = t.get("grid") or []
                title, grid = split_title(grid)
                grid, st1 = merge_fragments(grid)
                grid, st2 = fix_columns(grid)
                if not grid:
                    continue
                tables_out.append({
                    **t,
                    "title": title,
                    "grid": grid,
                    "rows": len(grid),
                    "cols": max((len(r) for r in grid), default=0),
                    "frag_rows": sum(1 for r in grid
                                     if len(nonempty(r)) == 1 and not has_digit(nonempty(r)[0][1])),
                    "clean_stats": {**st1, **st2},
                })
                doc["tables"] += 1
                doc["rows_in"] += len(t.get("grid") or [])
                doc["rows_out"] += len(grid)
                if title:
                    doc["titles"] += 1
                for k in keys:
                    doc[k] += st1.get(k, 0) + st2.get(k, 0)
            if tables_out:
                recs_out.append({"page": rec["page"], "tables": tables_out})

        with (DST / f.name).open("w", encoding="utf-8") as out:
            for rec in recs_out:
                out.write(json.dumps(rec, ensure_ascii=False) + "\n")

        report["docs"] += 1
        for k in ("tables", "rows_in", "rows_out", "titles", *keys):
            report[k] += doc[k]
        report["detail"].append(doc)
        print(f"{f.stem}: {doc['tables']} 张 / 行 {doc['rows_in']} → {doc['rows_out']} / "
              f"标题 {doc['titles']} / 并入下行 {doc['merged_to_next']} / "
              f"首列修正 {doc['merged_first_col']}", flush=True)

    report["merge_ratio"] = round(report["merged_rows"] / max(report["rows_in"], 1), 3)
    REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n完成 {report['docs']} 份：{report['tables']} 张表，行 {report['rows_in']} → {report['rows_out']}；"
          f"删空行 {report['blank_rows']}，并上行 {report['merged_rows']}，并下行 {report['merged_to_next']}，"
          f"剥标题 {report['titles']}，首列修正 {report['merged_first_col']}，"
          f"删尾空列 {report['dropped_tail_cols']}", flush=True)


if __name__ == "__main__":
    main()

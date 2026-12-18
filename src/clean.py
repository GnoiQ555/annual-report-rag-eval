"""清洗：去页眉页脚、去页码和目录点线、合并断行、规范字符。

输入 data/processed/text/{doc_id}.jsonl，输出 data/processed/clean/{doc_id}.jsonl。
"""
from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import CLEAN_DIR, PROCESSED_DIR, TEXT_DIR, ensure_dirs

# 页码：整行只有数字，可能带横线
RE_PAGE_NO = re.compile(r"^[-—–\s]*\d{1,4}[-—–\s]*$")
# 目录行：一串点线 + 页码
RE_TOC = re.compile(r"[.·…]{3,}\s*\d{1,4}\s*$")
# 句末标点：行尾是这些就认为句子结束，不用跟下一行合并
END_PUNCT = "。！？；：”』）)】\]%…"
# 标题形态：遇到这些开头的行不跟上一行合并
RE_HEADING = re.compile(
    r"^(第[一二三四五六七八九十百]+[节章]|[一二三四五六七八九十]+、|[（(][一二三四五六七八九十\d]+[）)]|\d+[.、]\d*)"
)
# 表格行：一行里有 3 个以上带数字的字段（“343,360,825 285,709,729 1,865,278”），
# 合并会把这些数字粘成一串，读表就废了，所以表格行一律不合并
def _is_table_row(line: str) -> bool:
    parts = line.split()
    if len(parts) < 3:
        return False
    return sum(1 for p in parts if any(ch.isdigit() for ch in p)) >= 3


def _repeat_lines(pages: list[dict], min_ratio: float = 0.3, max_len: int = 40) -> set[str]:
    """在超过 min_ratio 比例的页面上重复出现的短行 → 页眉/页脚。"""
    seen: dict[str, set[int]] = {}
    for p in pages:
        for line in {ln.strip() for ln in p["text"].split("\n")}:
            if line and len(line) <= max_len:
                seen.setdefault(line, set()).add(p["page"])
    need = max(3, int(len(pages) * min_ratio))
    return {line for line, ps in seen.items() if len(ps) >= need}


def _normalize(text: str) -> str:
    text = text.replace("\u3000", " ").replace("\xa0", " ").replace("\u200b", "")
    text = text.replace("（", "（").replace("）", "）")  # 占位，保持中文括号
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{2,}", "\n", text)
    return text.strip()


def _merge_lines(lines: list[str]) -> list[str]:
    """PDF 换行是排版换行，不是句子的结束：没到句末就接到下一行。"""
    out: list[str] = []
    for line in lines:
        if not line:
            continue
        if out:
            prev = out[-1]
            prev_open = prev and prev[-1] not in END_PUNCT
            cur_ok = (
                not RE_HEADING.match(line)
                and not RE_PAGE_NO.match(line)
                and not RE_TOC.search(line)
                and len(prev) >= 20
            )
            not_table = (
                not _is_table_row(prev)
                and not _is_table_row(line)
                and not (prev[-1].isdigit() and line[0].isdigit())
            )
            if prev_open and cur_ok and not_table and line.count(" ") <= 4:
                out[-1] = prev + line
                continue
        out.append(line)
    return out


def clean_pages(pages: list[dict]) -> tuple[list[dict], dict]:
    repeats = _repeat_lines(pages)
    kept_pages, dropped_lines, chars_in, chars_out = [], 0, 0, 0

    for p in pages:
        chars_in += len(p["text"])
        raw_lines = p["text"].split("\n")
        kept = []
        for raw in raw_lines:
            line = raw.strip()
            if not line:
                continue
            if line in repeats or RE_PAGE_NO.match(line) or RE_TOC.search(line):
                dropped_lines += 1
                continue
            kept.append(line)
        text = _normalize("\n".join(_merge_lines(kept)))
        chars_out += len(text)
        kept_pages.append({"page": p["page"], "text": text})

    return kept_pages, {
        "repeat_headers": len(repeats),
        "dropped_lines": dropped_lines,
        "chars_in": chars_in,
        "chars_out": chars_out,
        "keep_ratio": round(chars_out / chars_in, 3) if chars_in else 0.0,
    }


def run() -> list[dict]:
    ensure_dirs()
    CLEAN_DIR.mkdir(parents=True, exist_ok=True)
    files = sorted(TEXT_DIR.glob("*.jsonl"))
    if not files:
        print("[clean] 还没解析结果，先跑 parse", flush=True)
        return []

    stats, t0 = [], time.time()
    for n, f in enumerate(files, start=1):
        pages = [json.loads(line) for line in f.read_text(encoding="utf-8").splitlines() if line]
        cleaned, s = clean_pages(pages)
        s["doc_id"] = f.stem
        s["pages"] = len(cleaned)
        stats.append(s)
        with (CLEAN_DIR / f.name).open("w", encoding="utf-8") as out:
            for p in cleaned:
                out.write(json.dumps(p, ensure_ascii=False) + "\n")
        if n % 10 == 0 or n == len(files):
            print(f"[clean] {n}/{len(files)}", flush=True)

    report = {
        "docs": len(stats),
        "chars_in": sum(s["chars_in"] for s in stats),
        "chars_out": sum(s["chars_out"] for s in stats),
        "dropped_lines": sum(s["dropped_lines"] for s in stats),
        "seconds": round(time.time() - t0, 1),
        "detail": stats,
    }
    report["keep_ratio"] = round(report["chars_out"] / report["chars_in"], 3) if report["chars_in"] else 0
    (PROCESSED_DIR / "clean_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    print(
        f"[clean] 完成：{report['docs']} 份，字符 {report['chars_in']} → {report['chars_out']} "
        f"（保留 {report['keep_ratio']:.1%}，删掉 {report['dropped_lines']} 行页眉/页码）",
        flush=True,
    )
    return stats


if __name__ == "__main__":
    run()

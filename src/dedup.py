"""去重：先精确哈希，再 MinHash 处理近似重复（同一份报告里目录/声明页反复出现）。

输入 data/processed/clean/*.jsonl，输出 data/processed/deduped/*.jsonl + dedup_report.json。
去重单位是「页」——年报里重复的多数是整页声明、目录、空白表格页。
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from datasketch import MinHash, MinHashLSH

from config import CLEAN_DIR, DEDUP_DIR, DEDUP_REPORT, PROCESSED_DIR, ensure_dirs

NUM_PERM = 64        # MinHash 置换数，越大越准越慢
LSH_THRESHOLD = 0.85  # 相似度超过这个就当重复
SHINGLE = 4          # 4 个字符一个 shingle（中文按字符）
MIN_KEEP = 120       # 太短的页不做近似去重（避免误杀表格页）


def _exact_hash(text: str) -> str:
    normalized = "".join(text.split())
    return hashlib.sha1(normalized.encode("utf-8")).hexdigest()


def _minhash(text: str) -> MinHash:
    m = MinHash(num_perm=NUM_PERM)
    compact = "".join(text.split())
    for i in range(0, max(1, len(compact) - SHINGLE + 1)):
        m.update(compact[i : i + SHINGLE].encode("utf-8"))
    return m


def run() -> dict:
    ensure_dirs()
    DEDUP_DIR.mkdir(parents=True, exist_ok=True)
    files = sorted(CLEAN_DIR.glob("*.jsonl"))
    if not files:
        print("[dedup] 还没有清洗结果，先跑 clean", flush=True)
        return {}

    lsh = MinHashLSH(threshold=LSH_THRESHOLD, num_perm=NUM_PERM)
    seen_exact: dict[str, str] = {}   # 哈希 → 第一次出现的 doc_id:page
    stats = {"pages_in": 0, "exact_dup": 0, "near_dup": 0, "kept": 0, "docs": 0}
    detail = []
    t0 = time.time()

    for f in files:
        doc_id = f.stem
        pages = [json.loads(line) for line in f.read_text(encoding="utf-8").splitlines() if line]
        kept_pages, exact, near = [], 0, 0

        for p in pages:
            stats["pages_in"] += 1
            text = p["text"]
            if len(text.strip()) < 20:      # 空白页直接丢
                continue
            h = _exact_hash(text)
            if h in seen_exact:
                exact += 1
                continue
            if len("".join(text.split())) >= MIN_KEEP:
                mh = _minhash(text)
                hit = lsh.query(mh)
                if hit:
                    near += 1
                    continue
                key = f"{doc_id}:p{p['page']}"
                lsh.insert(key, mh)
            seen_exact[h] = f"{doc_id}:p{p['page']}"
            kept_pages.append(p)

        stats["exact_dup"] += exact
        stats["near_dup"] += near
        stats["kept"] += len(kept_pages)
        stats["docs"] += 1
        detail.append({"doc_id": doc_id, "pages_in": len(pages), "kept": len(kept_pages), "exact_dup": exact, "near_dup": near})

        with (DEDUP_DIR / f.name).open("w", encoding="utf-8") as out:
            for p in kept_pages:
                out.write(json.dumps(p, ensure_ascii=False) + "\n")

    dup_total = stats["exact_dup"] + stats["near_dup"]
    report = {
        **stats,
        "dup_total": dup_total,
        "dup_rate": round(dup_total / stats["pages_in"], 4) if stats["pages_in"] else 0.0,
        "seconds": round(time.time() - t0, 1),
        "detail": detail,
    }
    DEDUP_REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(
        f"[dedup] 完成：{stats['pages_in']} 页 → 保留 {stats['kept']} 页；"
        f"精确重复 {stats['exact_dup']}、近似重复 {stats['near_dup']}，重复率 {report['dup_rate']:.2%}",
        flush=True,
    )
    return report


if __name__ == "__main__":
    run()

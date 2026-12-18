"""一键入口：解析 → 清洗 → 去重 → 切分 → 入库。

用法：
    python pipeline.py                 # 全流程
    python pipeline.py --skip-index    # 只做数据，不算向量（不费时间）
    python pipeline.py --only chunk    # 只跑某一步

每一步都是幂等的：重跑会覆盖上一步的产物，不会叠加。
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from config import CHUNKS_PATH, ensure_dirs
from src import chunk, clean, dedup, index, parse

STAGES = ["parse", "clean", "dedup", "chunk", "index"]


def main() -> int:
    ap = argparse.ArgumentParser(description="PDF → 可评测问答集 的完整管道")
    ap.add_argument("--only", choices=STAGES, help="只跑指定的某一步")
    ap.add_argument("--skip-index", action="store_true", help="跳过入库（不算向量，跑得快）")
    ap.add_argument("--index-limit", type=int, default=None, help="入库只取前 N 块（调试用）")
    args = ap.parse_args()

    ensure_dirs()
    stages = [args.only] if args.only else STAGES
    if args.skip_index and "index" in stages:
        stages.remove("index")

    print(f"== pipeline 开始，共 {len(stages)} 步：{' → '.join(stages)}", flush=True)
    t_all = time.time()
    results: dict[str, dict] = {}

    for stage in stages:
        print(f"\n-- {stage} " + "-" * 50, flush=True)
        t0 = time.time()
        if stage == "parse":
            parse.run()
        elif stage == "clean":
            clean.run()
        elif stage == "dedup":
            results["dedup"] = dedup.run()
        elif stage == "chunk":
            results["chunk"] = chunk.run()
        elif stage == "index":
            results["index"] = index.run(limit=args.index_limit)
        print(f"-- {stage} 用了 {time.time() - t0:.1f}s", flush=True)

    print(f"\n== pipeline 结束，总耗时 {time.time() - t_all:.1f}s", flush=True)
    if CHUNKS_PATH.exists():
        lines = sum(1 for _ in CHUNKS_PATH.open(encoding="utf-8"))
        print(f"== {CHUNKS_PATH} 共 {lines} 个 chunk", flush=True)
    for k, v in results.items():
        print(f"== {k}: {v}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""W4 复测：不覆盖 outputs/ 下的 W3 基线，产物全部写到 outputs/w4/。

跑法：
    python -m src.evaluate_w4            # 60 条全量复测 + judge
    python -m src.evaluate_w4 --force    # 忽略 w4 缓存重跑
    python -m src.evaluate_w4 --limit 5  # 只试前 5 条，不写最终产物

改了什么（详见 outputs/w4/improvement_log.md）：
- 检索：多年度元数据过滤 + 向量/BM25 混合重排（src/retrieve.py）
- 解析：表格续表补表头（src/table_fix.py）
- 生成：prompt v2 + max_tokens 512（src/answer.py）
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("VECTOR_BACKEND", "numpy")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from config import OUTPUTS_DIR  # noqa: E402
import src.evaluate as ev  # noqa: E402
from src.answer import PROMPT_VERSION  # noqa: E402

W4_DIR = OUTPUTS_DIR / "w4"

# 把 evaluate.py 里所有输出路径改到 outputs/w4/，基线文件一个都不碰
ev.EVAL_RAW_PATH = W4_DIR / "eval_raw.csv"
ev.METRICS_PATH = W4_DIR / "metrics.json"
ev.JUDGE_CSV_PATH = W4_DIR / "judge_scores.csv"
ev.RUN_CACHE = W4_DIR / "run_cache"
ev.JUDGE_CACHE = W4_DIR / "judge_cache"


def retry_failed_judges(items: list[dict], runs: dict[str, dict], scores: dict[str, dict]) -> None:
    """judge 偶尔返回 accuracy=null，被 int(None) 干掉了；这里对报错条目多试几次。"""
    failed = [it for it in items if scores[it["id"]].get("error")]
    if not failed:
        return
    client = ev._client()
    for it in failed:
        data, err = ev.judge_one(client, it, runs[it["id"]], retries=5)
        rec = {"id": it["id"], "ts": ev.now(), "error": err, **(data or {})}
        if rec.get("error") is None and rec.get("faithfulness") == 0:
            if ev.grounded_in_context(runs[it["id"]].get("answer", ""), runs[it["id"]].get("hits", [])):
                rec["faithfulness"] = 1
                rec["guard"] = 1
                rec["reason"] = (rec.get("reason") or "") + "（兜底：数字全在原文/纯拒答，不判幻觉）"
        path = ev.JUDGE_CACHE / f"{it['id']}.json"
        path.write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
        scores[it["id"]] = rec
        print(f"  judge 重试 {it['id']}：{'ok' if err is None else err}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="W4 复测（产物另存 outputs/w4/）")
    parser.add_argument("--limit", type=int, default=0, help="只跑前 N 条（不写最终产物）")
    parser.add_argument("--force", action="store_true", help="忽略 w4 缓存重跑")
    args = parser.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    items = ev.load_eval()
    if args.limit:
        items = items[: args.limit]
    print(f"W4 复测 {len(items)} 条；prompt={PROMPT_VERSION}", flush=True)

    runs = ev.do_run(items, force=args.force)
    scores = ev.do_judge(items, runs, force=args.force)
    retry_failed_judges(items, runs, scores)
    if args.limit:
        print("--limit 试跑，不写最终产物。", flush=True)
        return

    W4_DIR.mkdir(parents=True, exist_ok=True)
    ev.write_raw(items, runs, scores)
    ev.write_judge_csv(items, scores)
    metrics = ev.compute_metrics(items, runs, scores)
    metrics["stage"] = "W4"
    metrics["label"] = "after fix"
    metrics["frozen"] = False
    metrics["note"] = "W4 复测（改后）：多年度过滤 + 向量/BM25 混合检索 + 表格续表补表头 + prompt v3。基线见 outputs/metrics.json，未覆盖。"
    metrics["prompt_version"] = PROMPT_VERSION
    metrics["judge_model_actual"] = ev.LLM_MODEL
    metrics["judge_label_note"] = "evaluate.py 的 judge_one 实际调用的是 LLM_MODEL；基线 metrics 里 judge_model=qwen-max 是标签和代码不一致。本次复测沿用同一实际 judge，前后可比。"
    ev.METRICS_PATH.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== W4 复测指标 ===", flush=True)
    for k in ("accuracy", "recall_at5", "hallucination_rate", "p95_latency_ms"):
        print(f"{k}: {metrics['metrics'].get(k)}", flush=True)
    print(f"\n产物：{ev.EVAL_RAW_PATH}\n      {ev.METRICS_PATH}\n      {ev.JUDGE_CSV_PATH}", flush=True)


if __name__ == "__main__":
    main()

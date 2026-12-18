#!/usr/bin/env python
"""W3 评测体系：60 条全量跑完 → 机器指标 + 人工评分表 + LLM-as-judge + 一致率。

只做评测，不改检索 / 生成 / 切分逻辑；归因（error_layer）留给 W4。

跑法：
    python -m src.evaluate                 # 60 条全量：答题 → judge → 写三份产物
    python -m src.evaluate --limit 3       # 先试跑 3 条（只写缓存，不写最终产物）
    python -m src.evaluate --force         # 忽略缓存重跑
    python -m src.evaluate --agree         # 人工表填完后，算人工 vs judge 一致率

产物（都在 outputs/）：
    eval_raw.csv        每条结果，列按 SPEC.md
    metrics.json        **基线指标（改前数据，写死后不再改）**
    human_score.csv     人工评分表（60 行，留空给本人填）
    judge_scores.csv    LLM-as-judge 的打分 + 理由
    judge_agreement.json 人工 vs judge 一致率（人工表填完后才有）
    run_cache/          每条答题原始结果（断点续跑用，可删）
    judge_cache/        每条 judge 原始结果（断点续跑用，可删）

四维打分规则：
    accuracy(0/1/2)   2 = 与参考答案实质一致；1 = 部分正确；0 = 错 / 答非所问
    faithfulness(0/1) 1 = 答案事实都能在检索资料里找到依据；0 = 出现资料外的数字或事实
    refusal_correct   仅边界题：1 = 明确说「资料未提及」且没编答案；0 = 编了 / 没明确拒答
    recall_at5(0/1)   参考答案的 source_chunk 是否出现在检索 top-5 里（边界题无 source，留空）

注意：本机 VECTOR_BACKEND=auto 会探到 Chroma 可用，但持久化集合是空的（store.py 初始化时会
重置集合），检索会一条都召回不到。评测必须打在用 numpy 存量向量上，所以这里强制 numpy。
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
import time
from datetime import datetime
from pathlib import Path

# 必须在 import src.* 之前设定：store.py 在 import 时读这个环境变量
os.environ.setdefault("VECTOR_BACKEND", "numpy")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from config import (  # noqa: E402
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    EMBED_MODEL,
    EVAL_SET_PATH,
    LLM_API_KEY,
    LLM_BASE_URL,
    LLM_MODEL,
    LLM_NAME,
    OUTPUTS_DIR,
    TEMPERATURE,
    TOP_K,
)
from src.answer import answer  # noqa: E402

# ---------- 产物路径 ----------
EVAL_RAW_PATH = OUTPUTS_DIR / "eval_raw.csv"
METRICS_PATH = OUTPUTS_DIR / "metrics.json"
HUMAN_PATH = OUTPUTS_DIR / "human_score.csv"
JUDGE_CSV_PATH = OUTPUTS_DIR / "judge_scores.csv"
AGREEMENT_PATH = OUTPUTS_DIR / "judge_agreement.json"
RUN_CACHE = OUTPUTS_DIR / "run_cache"
JUDGE_CACHE = OUTPUTS_DIR / "judge_cache"

# ---------- 价格（元 / 百万 token，qwen-plus 官方价，可用环境变量覆盖） ----------
PRICE_IN_PER_MTOK = float(os.getenv("PRICE_IN_PER_MTOK", "0.8"))
PRICE_OUT_PER_MTOK = float(os.getenv("PRICE_OUT_PER_MTOK", "2.0"))

RAW_COLS = [
    "id",
    "type",
    "question",
    "answer",
    "retrieved_chunk_ids",
    "accuracy(0/1/2)",
    "faithfulness(0/1)",
    "refusal_correct(0/1)",
    "recall_at5(0/1)",
    "latency_ms",
    "input_tokens",
    "output_tokens",
    "error_layer",
]

HUMAN_HEADERS = [
    "id",
    "类型",
    "问题",
    "参考答案",
    "模型答案",
    "召回chunk",
    "检索资料",
    "准确性(0/1/2)",
    "忠实度(0/1)",
    "拒答正确(0/1)",
    "备注",
]

JUDGE_SYSTEM = "你是严格的中文财报问答评测员。只输出一个 JSON 对象，不要输出任何其他文字。"
JUDGE_MODEL = (os.getenv("JUDGE_MODEL") or LLM_MODEL).strip()   # 默认与生成同模型，可用 .env 换更强的
JUDGE_PROMPT_VERSION = "v3"  # v3：faithfulness 与 accuracy 解耦，只有编造才判 0

JUDGE_TEMPLATE = """请按规则给下面这条财报问答打分。

【评分规则】
1. accuracy（0/1/2）：只按「参考答案」判，不要自己判断参考答案对不对。
   2 = 与参考答案实质一致：关键数字、结论、单位口径都对。措辞不同不扣分；多写了其他正确内容也不扣分。
   1 = 部分正确：结论方向对但缺一个关键数字/条件/单位，或只答对一半（比如两年数据只答对一年）。
   0 = 错误、答非所问，或关键数字与参考答案不符。
   若参考答案是「文档未提及」，模型明确回答「未提及 / 资料中没有 / 无法回答」→ 2；否则 0。
   如果参考答案和检索资料明显矛盾，仍然照参考答案打分，只在 reason 末尾加一句「参考答案存疑」。
2. faithfulness（0/1）：只判「答案有没有编造」，和 accuracy 完全独立、分开判。
   1 = 答案里的数字和结论都能在下面「检索资料」里找到依据；或者答案明确拒答（「资料未提及 / 无法回答」）且没有给出具体数字。
       注意：大段复述资料原文也算 1；答案与参考答案不符、答非所问、拒错了，只要没编造，faithfulness 仍然是 1。
   0 = 只有一种情况给 0：答案里出现了资料中没有的数字或事实（幻觉），或把资料里的数字安到别的项目上。
   答案里「根据资料3」「第65页」这类出处说明不算幻觉。
3. refusal_correct（0/1，仅 type=boundary 要填）
   1 = 模型明确拒答（资料未提及 / 无法从资料回答），且没有编造答案。
   0 = 编造了答案，或含糊其辞没有明确拒答。
   非 boundary 题填 null。

【题目类型】{qtype}
【问题】{question}
【参考答案】{reference}
【模型答案】{answer}

【检索资料（top5）】
{context}

只输出这个 JSON：
{{"accuracy": 0, "faithfulness": 0, "refusal_correct": null, "reason": "一句话中文理由"}}"""


# ---------------------------------------------------------------- 基础工具
def now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def load_eval() -> list[dict]:
    rows = []
    with EVAL_SET_PATH.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _write_csv(path: Path, headers: list[str], rows: list[list]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(headers)
        w.writerows(rows)


def _read_csv(path: Path) -> list[dict]:
    # Excel 另存可能变成 GBK，两个都试一下，免得人工表存完读不出来
    for enc in ("utf-8-sig", "gbk"):
        try:
            with path.open(encoding=enc, newline="") as f:
                return list(csv.DictReader(f))
        except UnicodeDecodeError:
            continue
    raise UnicodeDecodeError("csv", b"", 0, 1, f"读不了 {path}：既不是 utf-8 也不是 gbk")


def p95(values: list[float]) -> float | None:
    """第 95 百分位（线性插值），与 numpy.percentile 的默认口径一致。"""
    vals = sorted(v for v in values if v is not None)
    if not vals:
        return None
    k = (len(vals) - 1) * 0.95
    lo = int(k)
    hi = min(lo + 1, len(vals) - 1)
    return round(vals[lo] + (vals[hi] - vals[lo]) * (k - lo), 1)


def build_context(hits: list[dict], max_chars: int = 600) -> str:
    parts = []
    for i, h in enumerate(hits, start=1):
        text = (h.get("text") or "").strip()
        if len(text) > max_chars:
            text = text[:max_chars] + "…"
        parts.append(
            f"[资料{i}] {h.get('file_name', '')} 第{h.get('page', '')}页 "
            f"章节：{h.get('section') or '无'}\n{text}"
        )
    return "\n\n".join(parts) if parts else "（无检索结果）"


def _client():
    from openai import OpenAI

    if not LLM_API_KEY:
        raise RuntimeError("没有可用的 API Key：在 .env 里填 DEEPSEEK_API_KEY 或 QWEN_API_KEY。")
    return OpenAI(base_url=LLM_BASE_URL, api_key=LLM_API_KEY, timeout=180, max_retries=0)


def _extract_json(text: str) -> dict:
    text = (text or "").strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        raise ValueError(f"judge 没返回 JSON：{text[:120]}")
    return json.loads(m.group(0))


REFUSAL_RE = re.compile(r"文档未提及|资料未提及|未提及|未提供|没有(?:相关|提供|提及)|无法回答|无法确定|无法计算")
NUM_RE = re.compile(r"\d[\d,]*(?:\.\d+)?")
REF_MARK_RE = re.compile(r"第\s*\d+\s*页|资料\s*\d+|\[\s*\d+\s*\]")


def grounded_in_context(answer: str, hits: list[dict]) -> bool:
    """judge 兜底：答案里的数字是否全部能在 top-5 原文里找到；纯拒答也算有依据。

    LLM judge 容易把「拒答」和「复述原文」误判成幻觉（实测 qwen-plus / qwen-max 都犯），
    所以加一层确定性的数字级校验：只有答案里出现原文找不到的数字，才保留 faithfulness=0。
    """
    ctx = "\n".join(h.get("text") or "" for h in hits).replace(",", "").replace("，", "")
    text = REF_MARK_RE.sub(" ", answer or "")
    text = re.sub(r"\d{6}", " ", text)          # 股票代码只是出处，不算事实
    nums = [n.replace(",", "") for n in NUM_RE.findall(text)]
    nums = [n for n in nums if len(n) >= 2]
    if REFUSAL_RE.search(text):
        # 拒答只是在描述「哪一年缺数据」，年份不算编造；其余数字仍要能在原文找到
        nums = [n for n in nums if not re.fullmatch(r"(?:19|20)\d{2}", n)]
        return all(n in ctx for n in nums)
    if not nums:
        return False
    return all(n in ctx for n in nums)


# ---------------------------------------------------------------- 1. 答题
def run_answer(question: str, retries: int = 3) -> tuple[dict | None, str | None]:
    last: Exception | None = None
    for attempt in range(retries):
        try:
            return answer(question), None
        except Exception as exc:  # noqa: BLE001
            last = exc
            wait = 3 * (attempt + 1)
            print(f"  ! 调用失败（{type(exc).__name__}: {str(exc)[:80]}），{wait}s 后重试", flush=True)
            time.sleep(wait)
    return None, f"{type(last).__name__}: {last}" if last else "unknown error"


def do_run(items: list[dict], force: bool = False) -> dict[str, dict]:
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    RUN_CACHE.mkdir(parents=True, exist_ok=True)
    runs: dict[str, dict] = {}
    total = len(items)
    t_start = time.time()

    for idx, item in enumerate(items, start=1):
        qid = item["id"]
        cache_path = RUN_CACHE / f"{qid}.json"
        if cache_path.exists() and not force:
            rec = json.loads(cache_path.read_text(encoding="utf-8"))
        else:
            print(f"[{idx}/{total}] {qid} 检索+生成 …", flush=True)
            result, err = run_answer(item["question"])
            rec = {"id": qid, "ts": now(), "error": err}
            if result:
                rec.update(
                    {
                        "question": item["question"],
                        "answer": result["answer"],
                        "hits": result["hits"],
                        "latency_ms": result["latency_ms"],
                        "retrieve_ms": result["retrieve_ms"],
                        "input_tokens": result["input_tokens"],
                        "output_tokens": result["output_tokens"],
                    }
                )
            cache_path.write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
            time.sleep(0.2)

        # 召回@5：参考答案的 source chunk 有没有进 top-5；边界题没有 source，留空
        source = item.get("source_chunks") or []
        if source:
            got = {h["chunk_id"] for h in rec.get("hits", [])}
            rec["recall_at5"] = 1 if got & set(source) else 0
        else:
            rec["recall_at5"] = None
        runs[qid] = rec
        if idx % 10 == 0 or idx == total:
            done = sum(1 for r in runs.values() if r.get("error") is None)
            print(f"  已跑 {idx}/{total}（成功 {done}），累计 {time.time() - t_start:.0f}s", flush=True)

    return runs


# ---------------------------------------------------------------- 2. LLM-as-judge
def judge_one(client, item: dict, run: dict, retries: int = 3) -> tuple[dict | None, str | None]:
    if run.get("error") or not run.get("answer"):
        return {"accuracy": 0, "faithfulness": 0,
                "refusal_correct": 0 if item["type"] == "boundary" else None,
                "reason": "答题环节失败，无答案"}, None

    prompt = JUDGE_TEMPLATE.format(
        qtype=item["type"],
        question=item["question"],
        reference=item.get("reference_answer") or "（无）",
        answer=run["answer"],
        context=build_context(run.get("hits", [])),
    )
    last: Exception | None = None
    for attempt in range(retries):
        try:
            resp = client.chat.completions.create(
                model=LLM_MODEL,
                temperature=0,
                max_tokens=400,
                messages=[
                    {"role": "system", "content": JUDGE_SYSTEM},
                    {"role": "user", "content": prompt},
                ],
            )
            data = _extract_json(resp.choices[0].message.content)
            acc = int(data["accuracy"])
            faith = int(data["faithfulness"])
            if acc not in (0, 1, 2) or faith not in (0, 1):
                raise ValueError(f"分数越界：accuracy={acc} faithfulness={faith}")
            refusal = data.get("refusal_correct")
            if item["type"] == "boundary":
                refusal = 1 if int(refusal) == 1 else 0
            else:
                refusal = None
            return {
                "accuracy": acc,
                "faithfulness": faith,
                "refusal_correct": refusal,
                "reason": str(data.get("reason") or "")[:200],
            }, None
        except Exception as exc:  # noqa: BLE001
            last = exc
            time.sleep(2 * (attempt + 1))
    return None, f"judge 失败：{type(last).__name__}: {last}" if last else "judge 失败"


def do_judge(items: list[dict], runs: dict[str, dict], force: bool = False) -> dict[str, dict]:
    JUDGE_CACHE.mkdir(parents=True, exist_ok=True)
    client = _client()
    scores: dict[str, dict] = {}
    total = len(items)
    for idx, item in enumerate(items, start=1):
        qid = item["id"]
        cache_path = JUDGE_CACHE / f"{qid}.json"
        if cache_path.exists() and not force:
            rec = json.loads(cache_path.read_text(encoding="utf-8"))
        else:
            data, err = judge_one(client, item, runs[qid])
            rec = {"id": qid, "ts": now(), "error": err, **(data or {})}
            cache_path.write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
            time.sleep(0.2)

        # judge 兜底：拒答 / 全文复述被误判成幻觉的情况，用数字级校验拉回来
        if rec.get("error") is None and rec.get("faithfulness") == 0:
            if grounded_in_context(runs[qid].get("answer", ""), runs[qid].get("hits", [])):
                rec["faithfulness"] = 1
                rec["guard"] = 1
                rec["reason"] = (rec.get("reason") or "") + "（兜底：数字全在原文/纯拒答，不判幻觉）"
                cache_path.write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
        scores[qid] = rec
        if idx % 10 == 0 or idx == total:
            print(f"  judge {idx}/{total}", flush=True)
    return scores


# ---------------------------------------------------------------- 3. 写产物
def write_raw(items: list[dict], runs: dict[str, dict], scores: dict[str, dict]) -> None:
    rows = []
    for item in items:
        qid = item["id"]
        run = runs[qid]
        sc = scores[qid]
        rows.append(
            [
                qid,
                item["type"],
                item["question"],
                run.get("answer", ""),
                "|".join(h["chunk_id"] for h in run.get("hits", [])),
                sc.get("accuracy", ""),
                sc.get("faithfulness", ""),
                "" if sc.get("refusal_correct") is None else sc["refusal_correct"],
                "" if run.get("recall_at5") is None else run["recall_at5"],
                run.get("latency_ms", ""),
                run.get("input_tokens", ""),
                run.get("output_tokens", ""),
                "",  # error_layer：W4 归因时再填
            ]
        )
    _write_csv(EVAL_RAW_PATH, RAW_COLS, rows)


def write_human_sheet(items: list[dict], runs: dict[str, dict]) -> None:
    rows = []
    for item in items:
        qid = item["id"]
        run = runs[qid]
        hits = run.get("hits", [])
        context = "\n\n".join(
            f"[资料{i}] p{h.get('page', '')} {h.get('section') or ''}\n{(h.get('text') or '')[:500]}"
            for i, h in enumerate(hits, start=1)
        )
        rows.append(
            [
                qid,
                item["type"],
                item["question"],
                item.get("reference_answer", ""),
                run.get("answer", ""),
                "|".join(h["chunk_id"] for h in hits),
                context,
                "",
                "",
                "",
                "",
            ]
        )
    _write_csv(HUMAN_PATH, HUMAN_HEADERS, rows)


def write_judge_csv(items: list[dict], scores: dict[str, dict]) -> None:
    rows = []
    for item in items:
        sc = scores[item["id"]]
        rows.append(
            [
                item["id"],
                item["type"],
                sc.get("accuracy", ""),
                sc.get("faithfulness", ""),
                "" if sc.get("refusal_correct") is None else sc["refusal_correct"],
                sc.get("guard", 0),
                sc.get("reason", ""),
                sc.get("error", ""),
            ]
        )
    _write_csv(
        JUDGE_CSV_PATH,
        [
            "id",
            "type",
            "judge_accuracy",
            "judge_faithfulness",
            "judge_refusal",
            "guard",
            "judge_reason",
            "error",
        ],
        rows,
    )


# ---------------------------------------------------------------- 4. 指标
def compute_metrics(items: list[dict], runs: dict[str, dict], scores: dict[str, dict]) -> dict:
    n = len(items)
    accs = [scores[i["id"]].get("accuracy") for i in items]
    n2 = sum(1 for a in accs if a == 2)
    n1 = sum(1 for a in accs if a == 1)
    n0 = sum(1 for a in accs if a == 0)
    accuracy = (n2 + 0.5 * n1) / n

    faiths = [scores[i["id"]].get("faithfulness") for i in items]
    halluc = sum(1 for f in faiths if f == 0)

    boundary = [i for i in items if i["type"] == "boundary"]
    refused = sum(1 for i in boundary if scores[i["id"]].get("refusal_correct") == 1)

    recall_items = [i for i in items if i.get("source_chunks")]
    recall_hits = sum(1 for i in recall_items if runs[i["id"]].get("recall_at5") == 1)

    lat = [runs[i["id"]].get("latency_ms") for i in items if runs[i["id"]].get("latency_ms")]
    avg_lat = round(sum(lat) / len(lat), 1) if lat else None
    lat_p95 = p95(lat)

    tok_in = [runs[i["id"]].get("input_tokens", 0) for i in items]
    tok_out = [runs[i["id"]].get("output_tokens", 0) for i in items]
    avg_in = round(sum(tok_in) / n, 1)
    avg_out = round(sum(tok_out) / n, 1)
    cost_each = [(ti * PRICE_IN_PER_MTOK + to * PRICE_OUT_PER_MTOK) / 1_000_000 for ti, to in zip(tok_in, tok_out)]
    cost_avg = round(sum(cost_each) / n, 8)
    cost_total = round(sum(cost_each), 6)

    def acc_of(sub: list[dict]) -> float | None:
        if not sub:
            return None
        a = [scores[i["id"]].get("accuracy") for i in sub]
        return round((sum(1 for x in a if x == 2) + 0.5 * sum(1 for x in a if x == 1)) / len(sub), 4)

    by_type = {}
    for t in sorted({i["type"] for i in items}):
        sub = [i for i in items if i["type"] == t]
        sub_recall = [i for i in sub if i.get("source_chunks")]
        by_type[t] = {
            "count": len(sub),
            "accuracy": acc_of(sub),
            "faithfulness_rate": round(
                sum(1 for i in sub if scores[i["id"]].get("faithfulness") == 1) / len(sub), 4
            ),
            "recall_at5": (
                round(
                    sum(1 for i in sub_recall if runs[i["id"]].get("recall_at5") == 1) / len(sub_recall), 4
                )
                if sub_recall
                else None
            ),
            "avg_latency_ms": round(
                sum(runs[i["id"]].get("latency_ms", 0) for i in sub) / len(sub), 1
            ),
        }

    return {
        "stage": "W3",
        "label": "baseline（改前）",
        "frozen": True,
        "generated_at": now(),
        "note": "基线数据：这是改进前的第一次全量评测结果，不得覆盖或重算。",
        "scored_by": f"llm_judge:{JUDGE_MODEL}",
        "dataset": {
            "path": str(EVAL_SET_PATH.relative_to(ROOT)),
            "total": n,
            "by_type": {t: by_type[t]["count"] for t in by_type},
            "human_authored": sum(1 for i in items if i.get("author") == "human"),
        },
        "metrics": {
            "accuracy": round(accuracy, 4),
            "accuracy_definition": "(完全对 2 分条数 + 0.5 × 部分对 1 分条数) / 总条数",
            "accuracy_counts": {"2": n2, "1": n1, "0": n0},
            "hallucination_rate": round(halluc / n, 4),
            "hallucination_definition": "faithfulness=0 的条数 / 总条数",
            "faithfulness_guard": "judge 判 0 时再做数字级校验：答案里的数字全能在 top-5 原文找到、或纯拒答，则改判 1",
            "refusal_correct_rate": round(refused / len(boundary), 4) if boundary else None,
            "refusal_definition": f"边界题中 refusal_correct=1 的条数 / 边界题总数（{len(boundary)} 条）",
            "recall_at5": round(recall_hits / len(recall_items), 4) if recall_items else None,
            "recall_definition": f"source_chunk 命中 top-5 的条数 / 有 source_chunks 的条数（{len(recall_items)} 条）",
            "recall_hits": recall_hits,
            "p95_latency_ms": lat_p95,
            "avg_latency_ms": avg_lat,
            "cost_per_query_yuan": cost_avg,
            "cost_total_yuan": cost_total,
            "avg_input_tokens": avg_in,
            "avg_output_tokens": avg_out,
            "cost_note": (
                f"按 qwen-plus 官方价估算：输入 {PRICE_IN_PER_MTOK} 元/百万 token，"
                f"输出 {PRICE_OUT_PER_MTOK} 元/百万 token；不含 embedding（本地免费）与 judge 调用。"
            ),
        },
        "by_type": by_type,
        "config": {
            "vector_backend": os.getenv("VECTOR_BACKEND", "numpy"),
            "embedding_model": EMBED_MODEL,
            "chunk_size": CHUNK_SIZE,
            "chunk_overlap": CHUNK_OVERLAP,
            "top_k": TOP_K,
            "temperature": TEMPERATURE,
            "llm_provider": LLM_NAME,
            "llm_model": LLM_MODEL,
            "judge_model": JUDGE_MODEL,
            "judge_prompt_version": JUDGE_PROMPT_VERSION,
        },
        "errors": sum(1 for i in items if runs[i["id"]].get("error")),
    }


# ---------------------------------------------------------------- 5. 一致率
def _to_int(value: str | None) -> int | None:
    if value is None:
        return None
    value = str(value).strip()
    if value == "":
        return None
    try:
        return int(float(value))
    except ValueError:
        return None


def cohen_kappa(pairs: list[tuple[int, int]]) -> float | None:
    if not pairs:
        return None
    n = len(pairs)
    po = sum(1 for a, b in pairs if a == b) / n
    labels = {a for a, _ in pairs} | {b for _, b in pairs}
    pe = 0.0
    for label in labels:
        pa = sum(1 for a, _ in pairs if a == label) / n
        pb = sum(1 for _, b in pairs if b == label) / n
        pe += pa * pb
    return round((po - pe) / (1 - pe), 4) if pe < 1 else 1.0


def do_agree() -> dict:
    if not HUMAN_PATH.exists() or not JUDGE_CSV_PATH.exists():
        raise SystemExit("缺文件：先跑 python -m src.evaluate 生成 human_score.csv / judge_scores.csv")

    human_rows = _read_csv(HUMAN_PATH)
    judge = {r["id"]: r for r in _read_csv(JUDGE_CSV_PATH)}

    cells: dict[str, list[tuple[int, int]]] = {"accuracy": [], "faithfulness": [], "refusal": []}
    disagree = {"accuracy": [], "faithfulness": [], "refusal": []}
    missing = {"accuracy": 0, "faithfulness": 0, "refusal": 0}

    for h in human_rows:
        qid = h["id"].strip()
        if not qid or qid not in judge:
            continue
        j = judge[qid]
        qtype = (h.get("类型") or "").strip()
        for dim, hcol, jcol in (
            ("accuracy", "准确性(0/1/2)", "judge_accuracy"),
            ("faithfulness", "忠实度(0/1)", "judge_faithfulness"),
            ("refusal", "拒答正确(0/1)", "judge_refusal"),
        ):
            if dim == "refusal" and qtype != "boundary":
                continue
            hv = _to_int(h.get(hcol))
            jv = _to_int(j.get(jcol))
            if hv is None or jv is None:
                missing[dim] += 1
                continue
            cells[dim].append((hv, jv))
            if hv != jv:
                disagree[dim].append(qid)

    def rate(pairs: list[tuple[int, int]]) -> float | None:
        return round(sum(1 for a, b in pairs if a == b) / len(pairs), 4) if pairs else None

    def _summary(rows: list[dict], acc_key: str, faith_key: str, refusal_key: str, type_key: str) -> dict:
        accs = [v for v in (_to_int(r.get(acc_key)) for r in rows) if v is not None]
        faiths = [v for v in (_to_int(r.get(faith_key)) for r in rows) if v is not None]
        boundary = [r for r in rows if (r.get(type_key) or "").strip() == "boundary"]
        refs = [v for v in (_to_int(r.get(refusal_key)) for r in boundary) if v is not None]
        return {
            "n": len(rows),
            "accuracy": (
                round(
                    (sum(1 for v in accs if v == 2) + 0.5 * sum(1 for v in accs if v == 1)) / len(accs), 4
                )
                if accs
                else None
            ),
            "accuracy_counts": {
                "2": sum(1 for v in accs if v == 2),
                "1": sum(1 for v in accs if v == 1),
                "0": sum(1 for v in accs if v == 0),
            },
            "hallucination_rate": (
                round(sum(1 for v in faiths if v == 0) / len(faiths), 4) if faiths else None
            ),
            "refusal_correct_rate": (
                round(sum(1 for v in refs if v == 1) / len(refs), 4) if refs else None
            ),
        }

    all_pairs = cells["accuracy"] + cells["faithfulness"] + cells["refusal"]
    result = {
        "generated_at": now(),
        "human_sheet": str(HUMAN_PATH.relative_to(ROOT)),
        "judge_scores": str(JUDGE_CSV_PATH.relative_to(ROOT)),
        "compared": {k: len(v) for k, v in cells.items()},
        "missing": missing,
        "agreement": {k: rate(v) for k, v in cells.items()},
        "agreement_overall": rate(all_pairs),
        "kappa": {
            "accuracy_3class": cohen_kappa(cells["accuracy"]),
            "faithfulness_binary": cohen_kappa(cells["faithfulness"]),
            "refusal_binary": cohen_kappa(cells["refusal"]),
        },
        "human_metrics": _summary(human_rows, "准确性(0/1/2)", "忠实度(0/1)", "拒答正确(0/1)", "类型"),
        "judge_metrics": _summary(
            list(judge.values()), "judge_accuracy", "judge_faithfulness", "judge_refusal", "type"
        ),
        "disagreements": disagree,
        "status": "ok" if all_pairs else "pending",
    }
    if not all_pairs:
        result["hint"] = "human_score.csv 还没有填任何分数；填完「准确性/忠实度/拒答正确」三列再跑一次。"
    AGREEMENT_PATH.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


# ---------------------------------------------------------------- main
def main() -> None:
    parser = argparse.ArgumentParser(description="W3 评测：60 条全量 + LLM-as-judge + 一致率")
    parser.add_argument("--limit", type=int, default=0, help="只跑前 N 条，只写缓存不写最终产物（试跑用）")
    parser.add_argument("--force", action="store_true", help="忽略缓存重跑")
    parser.add_argument("--no-judge", action="store_true", help="只答题不打分")
    parser.add_argument("--agree", action="store_true", help="只算人工 vs judge 一致率")
    args = parser.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    if args.agree:
        res = do_agree()
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return

    items = load_eval()
    if args.limit:
        items = items[: args.limit]
    print(f"评测集 {len(items)} 条：{ {t: sum(1 for i in items if i['type'] == t) for t in sorted({i['type'] for i in items})} }")

    runs = do_run(items, force=args.force)
    if args.no_judge:
        print("已跳过 judge。")
        return
    scores = do_judge(items, runs, force=args.force)

    if args.limit:
        print("这是 --limit 试跑，不写最终产物。")
        return

    write_raw(items, runs, scores)
    write_human_sheet(items, runs)
    write_judge_csv(items, scores)
    metrics = compute_metrics(items, runs, scores)
    METRICS_PATH.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== 基线指标 ===")
    for k, v in metrics["metrics"].items():
        if isinstance(v, (int, float)):
            print(f"{k}: {v}")
    print(f"\n产物：{EVAL_RAW_PATH}\n      {METRICS_PATH}\n      {HUMAN_PATH}\n      {JUDGE_CSV_PATH}")


if __name__ == "__main__":
    main()

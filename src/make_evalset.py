"""造评测集：从 chunk 生成 40 条（事实 25 + 综合 15），另外 20 条边界/长尾必须人工写。

为什么要分两拨：
- 模型出题会偏向「它能答的部分」，全用模型出题准确率会虚高，面试一问就穿；
- 所以边界型（文档里没有答案）和长尾型（表格里的数字）留给人写，见 docs 里的说明。

用法：
    python src/make_evalset.py                 # 生成 40 条追加进 data/eval_set.jsonl
    python src/make_evalset.py --n-fact 5      # 先试跑 5 条看看效果
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import CHUNKS_PATH, EVAL_SET_PATH, LLM_API_KEY, LLM_BASE_URL, LLM_MODEL, LLM_NAME, TEMPERATURE

FACT_PROMPT = """你是财报问答评测集的出题人。下面是某上市公司年度报告中的一段原文。

出处：{context}
原文（第 {page} 页）：
{text}

请据此出 1 道「事实型」问题，遵守四条：
1. 问题里**必须写明公司和年份**（从上面的「出处」里取），例如「美的集团2022年……」
2. 答案必须能在这段原文里直接找到，是一个明确的数字、名称或结论
3. 参考答案里**必须带单位**（元 / 千元 / 百万元 / % 等），数字照抄原文，不要换算
4. 不要出需要跨段推理的问题，不要出原文里找不到答案的问题

只输出 JSON，不要任何解释：
{{"question": "问题", "reference_answer": "参考答案"}}"""

SYNTH_PROMPT = """你是财报问答评测集的出题人。下面是同一份年度报告里两个不同章节的原文。

出处：{context}

原文 A（第 {page_a} 页，章节：{section_a}）：
{text_a}

原文 B（第 {page_b} 页，章节：{section_b}）：
{text_b}

请出 1 道「综合型」问题，遵守三条：
1. 问题里**必须写明公司和年份**（从上面的「出处」里取）
2. 需要同时用到 A 和 B 才能答全（比如对比、合计、前后变化）
3. 参考答案里必须带单位

只输出 JSON，不要任何解释：
{{"question": "问题", "reference_answer": "参考答案（把两段的信息都讲清楚）"}}"""

RE_JSON = re.compile(r"\{.*\}", re.S)


def _client():
    from openai import OpenAI

    if not LLM_API_KEY:
        raise RuntimeError("没有可用的 API Key：在 .env 里填 DEEPSEEK_API_KEY 或 QWEN_API_KEY")
    return OpenAI(base_url=LLM_BASE_URL, api_key=LLM_API_KEY)


def _ask(client, prompt: str) -> dict | None:
    resp = client.chat.completions.create(
        model=LLM_MODEL,
        temperature=TEMPERATURE,
        messages=[{"role": "user", "content": prompt}],
    )
    raw = resp.choices[0].message.content
    m = RE_JSON.search(raw)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    if not obj.get("question") or not obj.get("reference_answer"):
        return None
    return obj


def load_chunks() -> list[dict]:
    with CHUNKS_PATH.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def useful_chunks(chunks: list[dict]) -> list[dict]:
    """挑「适合出题」的 chunk：正文够长、不是纯表格、不是目录声明页。"""
    out = []
    for c in chunks:
        text = c["text"]
        if c["char_len"] < 250:
            continue
        digits = sum(ch.isdigit() for ch in text)
        if digits / max(len(text), 1) > 0.3:      # 数字太多 = 表格页，模型出的题容易错
            continue
        if any(k in text for k in ("目录", "释义", "重要提示", "备查文件目录")):
            continue
        out.append(c)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-fact", type=int, default=25)
    ap.add_argument("--n-synth", type=int, default=15)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    chunks = load_chunks()
    pool = useful_chunks(chunks)
    rng = random.Random(args.seed)

    # 按文档分组，保证题目覆盖到不同公司/年份
    by_doc: dict[str, list[dict]] = {}
    for c in pool:
        by_doc.setdefault(c["doc_id"], []).append(c)
    docs = sorted(by_doc)
    rng.shuffle(docs)

    picked: list[dict] = []
    while len(picked) < args.n_fact and docs:
        for d in docs:
            if len(picked) >= args.n_fact:
                break
            cand = by_doc[d]
            if cand:
                picked.append(cand.pop(rng.randrange(len(cand))))
        docs = [d for d in docs if by_doc.get(d)]

    existing = []
    if EVAL_SET_PATH.exists():
        existing = [json.loads(line) for line in EVAL_SET_PATH.read_text(encoding="utf-8").splitlines() if line]
    next_id = len(existing) + 1

    client = _client()
    new_items: list[dict] = []

    print(f"[evalset] 事实型 {args.n_fact} 条 …", flush=True)
    for i, c in enumerate(picked, start=1):
        prompt = FACT_PROMPT.format(**c)
        obj = _ask(client, prompt)
        if not obj:
            print(f"[evalset] 第 {i} 条解析失败，跳过", flush=True)
            continue
        new_items.append(
            {
                "id": f"q{next_id:03d}",
                "type": "fact",
                "question": obj["question"],
                "reference_answer": obj["reference_answer"],
                "source_chunks": [c["chunk_id"]],
                "doc_ids": [c["doc_id"]],
                "author": "model",
                "notes": "",
            }
        )
        next_id += 1
        print(f"[evalset] fact {i}/{args.n_fact} ok", flush=True)

    print(f"[evalset] 综合型 {args.n_synth} 条 …", flush=True)
    done_synth = 0
    for d, cand in by_doc.items():
        if done_synth >= args.n_synth:
            break
        if len(cand) < 2:
            continue
        a, b = rng.sample(cand, 2)
        prompt = SYNTH_PROMPT.format(**{
            "context": a.get("context") or "",
            "page_a": a["page"], "section_a": a["section"], "text_a": a["text"],
            "page_b": b["page"], "section_b": b["section"], "text_b": b["text"],
        })
        obj = _ask(client, prompt)
        if not obj:
            continue
        new_items.append(
            {
                "id": f"q{next_id:03d}",
                "type": "synthesis",
                "question": obj["question"],
                "reference_answer": obj["reference_answer"],
                "source_chunks": [a["chunk_id"], b["chunk_id"]],
                "doc_ids": [d],
                "author": "model",
                "notes": "模型生成，待人工改写",
            }
        )
        next_id += 1
        done_synth += 1
        print(f"[evalset] synthesis {done_synth}/{args.n_synth} ok", flush=True)

    EVAL_SET_PATH.parent.mkdir(parents=True, exist_ok=True)
    with EVAL_SET_PATH.open("a", encoding="utf-8") as f:
        for item in new_items:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    print(f"[evalset] 完成：新增 {len(new_items)} 条 → {EVAL_SET_PATH}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

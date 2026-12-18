"""生成：把检索到的 chunk 拼成上下文，让 DeepSeek 用人话回答。

两条硬规则写进 prompt：
1. 只依据给定资料回答，资料里没有就说「未提及」，不要猜；
2. 数字照抄原文，不要换算、不要四舍五入。
评分时「准确性 / 忠实度 / 拒答」三个维度都靠这两条。
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import LLM_API_KEY, LLM_BASE_URL, LLM_MODEL, LLM_NAME, TEMPERATURE, TOP_K
from src.retrieve import search

SYSTEM_PROMPT = (
    "你是一个严谨的财报问答助手。只能依据给出的资料回答，不许用资料以外的知识。"
    "如果资料里找不到答案，直接回答「文档未提及」，不要猜测、不要拼凑。"
    "回答要简洁，涉及数字时照抄原文，并注明出自哪份文件第几页。"
)

USER_TEMPLATE = """资料：
{context}

问题：{question}

请依据上面的资料回答。"""


def build_context(hits: list[dict]) -> str:
    parts = []
    for i, h in enumerate(hits, start=1):
        parts.append(
            f"[资料{i}] 来源：{h['file_name']} 第{h['page']}页 章节：{h['section'] or '无'}\n{h['text']}"
        )
    return "\n\n".join(parts)


def _client():
    from openai import OpenAI

    if not LLM_API_KEY:
        raise RuntimeError(
            "没有可用的 API Key：在 .env 里填 DEEPSEEK_API_KEY 或 QWEN_API_KEY（填哪个用哪个）。"
        )
    return OpenAI(base_url=LLM_BASE_URL, api_key=LLM_API_KEY)


def answer(question: str, top_k: int = TOP_K, temperature: float = TEMPERATURE) -> dict:
    """检索 + 生成，返回一条完整记录（评测用的字段都在里面）。"""
    t0 = time.perf_counter()
    hits = search(question, top_k=top_k)
    t_retrieve = time.perf_counter() - t0

    client = _client()
    resp = client.chat.completions.create(
        model=LLM_MODEL,
        temperature=temperature,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": USER_TEMPLATE.format(context=build_context(hits), question=question)},
        ],
    )
    latency_ms = int((time.perf_counter() - t0) * 1000)
    usage = resp.usage

    return {
        "question": question,
        "answer": resp.choices[0].message.content.strip(),
        "retrieved_chunk_ids": [h["chunk_id"] for h in hits],
        "hits": hits,
        "latency_ms": latency_ms,
        "retrieve_ms": int(t_retrieve * 1000),
        "input_tokens": getattr(usage, "prompt_tokens", 0),
        "output_tokens": getattr(usage, "completion_tokens", 0),
    }


if __name__ == "__main__":
    q = sys.argv[1] if len(sys.argv) > 1 else "贵州茅台2024年的营业收入是多少？"
    r = answer(q)
    print("问题:", q)
    print("答案:", r["answer"])
    print(f"耗时 {r['latency_ms']}ms（检索 {r['retrieve_ms']}ms），tokens {r['input_tokens']}/{r['output_tokens']}")
    print("召回的 chunk:", ", ".join(r["retrieved_chunk_ids"]))

"""生成：把检索到的 chunk 拼成上下文，让 DeepSeek / 通义用人话回答。

两条硬规则写进 prompt：
1. 只依据给定资料回答，资料里没有就说「未提及」，不要猜；
2. 数字照抄原文、不换算，表格缺表头时不要猜列名/单位。

v2（W4）：加长度上限、禁止自我辩论、规定对比题先列两年数值再算差值。
W3 基线里 q005 生成了 2,256 字、反复推翻自己，最后还把「千元」写成「万元」；
P95 也被它拖到 8 秒。这里的 prompt 和 max_tokens 就是冲着这个改的。
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import LLM_API_KEY, LLM_BASE_URL, LLM_MODEL, LLM_NAME, TEMPERATURE, TOP_K
from src.retrieve import search

PROMPT_VERSION = "v3"

SYSTEM_PROMPT = (
    "你是严谨的财报问答助手，只能依据给出的资料回答，不使用资料外的知识。\n\n"
    "输出格式固定为两行：\n"
    "答案：<最终结论>\n"
    "依据：<文件名 第X页>\n\n"
    "规则：\n"
    "1. 资料里找不到答案：答案只写「文档未提及」。\n"
    "2. 只回答题目问的指标。题目明确要求「差值/合计/变化额/增减」时才做加减："
    "差值/变化额按后一年减前一年，问「相差」取绝对值；题目问其他指标（如人均创收、"
    "平均、比例）但资料没有直接给出数值时，答「文档未提及」，不要用人数、收入等自行推算。\n"
    "3. 一组数值必须来自同一张表、同一口径；同一指标在资料中出现多个不一致数值时，"
    "答「文档未提及」。\n"
    "4. 数字和单位照抄原文或表头；题目要求单位与原文不同时，可做一次换算，并同时写出"
    "原文数值和原文单位；资料没有明确单位时不要猜，写「单位未标明」。\n"
    "5. 题目只写「金额/余额/数」而未指定列名，且表格同一行有多个数值列时，"
    "把相关列带列名都列出。\n"
    "6. 先核对主体名，只用完全匹配的资料。\n"
    "7. 只输出上面两行，不要任何推理、草稿、自我纠正或备选答案；"
    "严禁出现「不对」「更正」「重新计算」「等等」「但是」「可能」。"
)

USER_TEMPLATE = """资料：
{context}

问题：{question}

请依据上面的资料回答。"""

MAX_TOKENS = 768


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
        max_tokens=MAX_TOKENS,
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

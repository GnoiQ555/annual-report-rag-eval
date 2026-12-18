"""检索：问题 → 向量 → 向量库里找最像的 top-k 个 chunk。

四件事：
1. BGE 要求查询加一句指令前缀（见 embed.QUERY_PREFIX）。
2. **元数据过滤**：问题里如果有年份或公司名，先把候选收窄到对应文档再算相似度。
   对比题（「2023年和2024年」「二者差值」）要把两个年份都放进来——W3 基线只取了
   第一个年份，导致 15 条综合题全部答「文档未提及」。
3. **混合检索**：向量负责语义，BM25（中文按字符二元组）负责公司名/指标名/表格里的
   精确词。短问题里「研发费用」「衍生金融资产」这类指标名，向量经常被长表格稀释，
   加 0.2 权重的词法分能把这些块拉回 top-5。
4. **表格读时修复**：续表缺表头时在送给生成模型前补上（见 table_fix.py），不改向量。
"""
from __future__ import annotations

import math
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import RAW_DIR, TOP_K
from src.embed import get_embedder
from src.store import get_store
from src.table_fix import enrich_hits

RE_YEAR = re.compile(r"(20\d\d)\s*年")
RE_YEAR_LOOSE = re.compile(r"(20\d\d)")
RE_COMPARE_YEARS = re.compile(r"(20\d\d)\s*年\s*(?:与|和|、|及|对比|相比)\s*(20\d\d)\s*年")
RE_RANGE_YEARS = re.compile(r"(20\d\d)\s*年\s*(?:至|到|~|—|-)\s*(20\d\d)\s*年")
COMPARE_HINTS = ("二者", "两年", "差值", "差额", "之和", "合计", "相比", "变化额", "之差", "变化", "对比")

# BM25 权重：0.2 是离线在 60 条评测集的 50 条有 source 题上试出来的
# （只试了 0.1/0.2/0.3/0.5 几个值，选召回最高的，不是精调）
LEXICAL_WEIGHT = 0.2
CANDIDATE_LIMIT = 5000     # 过滤后候选少，取多点给词法重排；无过滤时只用前 1000
CANDIDATE_LIMIT_NO_FILTER = 1000

_PUNCT = re.compile(r"[\s\u3000|,，。．\.、；;：:（）()\[\]【】《》<>“”\"'‘’—\-_/\\*#%]+")

_store = None
_embedder = None
_company_map: dict[str, str] | None = None


def _get():
    global _store, _embedder
    if _store is None:
        _store = get_store()
    if _embedder is None:
        _embedder = get_embedder()
    return _store, _embedder


def _companies() -> dict[str, str]:
    """公司名 → 股票代码，从 data/raw 的文件名解析（600036_招商银行_2023年度报告.pdf）。"""
    global _company_map
    if _company_map is None:
        mapping: dict[str, str] = {}
        for p in RAW_DIR.glob("*.pdf"):
            m = re.match(r"(\d{6})_(.+?)_(20\d\d)", p.stem)
            if m:
                mapping[m.group(2)] = m.group(1)
        _company_map = mapping
    return _company_map


def extract_years(question: str) -> list[str]:
    """从问题里取「该查哪几年的年报」。

    对比题要两个年份都留下；「2024年年度报告」里夹着的债券年份（如「2022年度第一期」）
    不能算，否则会把 2022 年报也拉进来。规则：
    - X年与/和/、/及 Y年  → 两个都要
    - 句子里有「二者/差值/合计...」且有多个 20xx年 → 都要
    - 其余 → 只取第一个年份
    """
    m = RE_COMPARE_YEARS.search(question) or RE_RANGE_YEARS.search(question)
    if m:
        return sorted({m.group(1), m.group(2)})
    if any(w in question for w in COMPARE_HINTS):
        ys = sorted(set(re.findall(r"(20\d\d)\s*年", question)))
        if len(ys) >= 2:
            return ys
    m = RE_YEAR.search(question) or RE_YEAR_LOOSE.search(question)
    return [m.group(1)] if m else []


def parse_filter(question: str, docs: list[str]) -> set[str] | None:
    """从问题里认出「公司 + 年份」，返回允许检索的 doc_id 集合；认不出就返回 None。"""
    years = extract_years(question)
    code = None
    for name, c in _companies().items():
        if name in question:
            code = c
            break

    if not years and not code:
        return None

    allowed = set()
    for d in docs:
        d_code, _, d_year = d.partition("_")
        if years and d_year not in years:
            continue
        if code and d_code != code:
            continue
        allowed.add(d)
    return allowed or None


def _norm(text: str) -> str:
    return _PUNCT.sub("", text or "").lower()


def _bigrams(text: str) -> list[str]:
    s = _norm(text)
    if len(s) < 2:
        return [s] if s else []
    return [s[i : i + 2] for i in range(len(s) - 1)]


def _bm25(query_tokens: list[str], docs_tokens: list[list[str]]) -> list[float]:
    """很轻的 BM25（中文按字符二元组），只在一道题的候选块里算。"""
    n = len(docs_tokens)
    qset = set(query_tokens)
    if not n or not qset:
        return [0.0] * n
    df: Counter = Counter()
    for toks in docs_tokens:
        for t in set(toks) & qset:
            df[t] += 1
    avgdl = sum(len(t) for t in docs_tokens) / max(n, 1)
    k1, b = 1.5, 0.75
    scores = [0.0] * n
    for i, toks in enumerate(docs_tokens):
        tf = Counter(t for t in toks if t in qset)
        if not tf:
            continue
        dl = len(toks)
        score = 0.0
        for t, f in tf.items():
            idf = math.log(1 + (n - df[t] + 0.5) / (df[t] + 0.5))
            score += idf * (f * (k1 + 1)) / (f + k1 * (1 - b + b * dl / max(avgdl, 1)))
        scores[i] = score
    return scores


def search(question: str, top_k: int = TOP_K) -> list[dict]:
    """返回 [{chunk_id, text, doc_id, file_name, page, section, score}]，score 越大越像。"""
    store, embedder = _get()
    allowed = parse_filter(question, store.doc_ids())
    vec = embedder.encode_queries([question])[0]
    limit = CANDIDATE_LIMIT if allowed else CANDIDATE_LIMIT_NO_FILTER
    candidates = store.search(vec, limit, allowed=allowed)
    if not candidates and allowed:                # 过滤太狠导致空结果，退回全库
        candidates = store.search(vec, limit)
    if not candidates:
        return []

    q_tokens = _bigrams(question)
    lex = _bm25(q_tokens, [_bigrams(h.get("text", "")) for h in candidates])
    lmax = max(lex) if lex else 0.0
    for h, l in zip(candidates, lex):
        h["dense_score"] = h.get("score", 0.0)
        h["lexical_score"] = round(float(l), 4)
        if lmax > 0:
            h["score"] = round(float(h.get("score", 0.0)) + LEXICAL_WEIGHT * (l / lmax), 4)

    candidates.sort(key=lambda h: h.get("score", 0.0), reverse=True)
    hits = candidates[:top_k]
    return enrich_hits(hits)


if __name__ == "__main__":
    q = sys.argv[1] if len(sys.argv) > 1 else "招商银行2023年营业收入同比增长多少？"
    store, _ = _get()
    flt = parse_filter(q, store.doc_ids())
    print(f"问题：{q}\n过滤条件：{sorted(flt) if flt else '无'}\n")
    for i, h in enumerate(search(q), start=1):
        print(f"{i}. [{h['score']:.3f}] {h['doc_id']} p{h['page']} {h['section']} :: {h['text'][:80]}")

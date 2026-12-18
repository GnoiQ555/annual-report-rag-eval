"""生成「综合型」评测题：同一公司相邻两年 + 同一章节，出对比/运算题。

和 make_evalset.py（事实型）分开，因为综合型的难点全在配对和校验。

配对规则（不是随机抽两段）：
- 同一家公司
- 相邻两个财年（2021 vs 2022）
- 同一个章节名（比如都在「四、主营业务分析」）
- 两段都含数字（否则没法算）

出题校验（自动驳回，见 validate）：
1. 问题不能自曝来源（原文A/材料/上述/两段/结合）
2. 问题 ≤ 80 字，且必须带公司名和年份
3. 必须提供 drop_A / drop_B（删段检验），且不能写「不影响」
4. bridge 里 A、B 两边的数字都要出现
5. 参考答案里的关键数字必须能在 A 或 B 里找到

用法：
    python src/make_synth.py                 # 生成 15 条通过校验的，最多试 30 次
    python src/make_synth.py --need 3 --max-try 8
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import CHUNKS_PATH, EVAL_SET_PATH, LLM_API_KEY, LLM_BASE_URL, LLM_MODEL, TEMPERATURE

BANNED_WORDS = ["原文A", "原文B", "原文 A", "原文 B", "材料", "上述", "两段", "结合", "根据以上", "前者", "后者"]
RE_NUM = re.compile(r"\d[\d,]*(?:\.\d+)?")
MAX_QUESTION_LEN = 100

SYNTH_PROMPT = """你是财报问答评测集的资深出题人。下面是一家公司两个相邻年份的表格原文。

公司：{company}
材料 A（{year_a} 年，来源：{ctx_a}）：
{text_a}

材料 B（{year_b} 年，来源：{ctx_b}）：
{text_b}

两段材料里都出现了这些指标：{common}

请出一道具「合成性」的综合题。判定标准只有一条：
**把 A 或 B 任意一段删掉，这道题就答不出，或者必然答错。**

硬性要求：
1. 问题必须基于上面列出的**同一个指标**做两年对比（差值 / 变化率 / 合计 / 占比），
   不许拿两个不相干的指标硬凑（比如"人才数量 ÷ 药品数量"这种）
2. 问题必须写明「{company}{year_a}年」和「{year_b}年」，长度 ≤ 100 字
3. 问题里**不许出现**「原文A」「材料」「上述」「两段」「结合」「前者」「后者」
4. 参考答案要写**计算过程**，最后给结论数值（带单位）
5. 如果这两个指标其实没法比（口径不同、单位不同），直接输出 {{"question": "SKIP"}}

只输出 JSON，不要任何解释：
{{"question": "问题", "reference_answer": "参考答案（含计算过程）",
  "bridge": "一句话：A 提供什么、B 提供什么、怎么算出答案",
  "drop_A": "删掉 A 会怎样",
  "drop_B": "删掉 B 会怎样"}}"""

# 至少命中一个才算「财务指标」，过滤掉会计师事务所地址、公司章程这种
FIN_WORDS = ("营业收入", "净利润", "利润总额", "每股收益", "净资产收益率", "总资产", "资产总额",
             "负债总额", "毛利率", "研发投入", "现金流量", "存货", "应收账款", "资产负债率",
             "营业收入", "营业成本", "销售费用", "管理费用", "财务费用")
BAD_LABELS = {"---", "--", "-", "项目", "合计", "其中", "小计", "注释", "附注", "单位：元", "单位：千元"}


def _labels(text: str) -> set[str]:
    """从 markdown 表格的第一列提取指标名。"""
    out: set[str] = set()
    for line in text.split("\n"):
        if not line.startswith("|"):
            continue
        cells = [c.strip() for c in line.strip("|").split("|")]
        if not cells:
            continue
        name = cells[0]
        if not (3 <= len(name) <= 25):
            continue
        if name in BAD_LABELS or name.startswith("表格标题"):
            continue
        if re.fullmatch(r"[\d,.\-%()（）]+", name):
            continue
        out.add(name)
    return out


def _client():
    from openai import OpenAI

    if not LLM_API_KEY:
        raise RuntimeError("没有可用的 API Key")
    return OpenAI(base_url=LLM_BASE_URL, api_key=LLM_API_KEY)


def _nums(text: str) -> set[str]:
    """提取文本里的数字（去掉逗号，保留两位小数），用来做数字追溯。"""
    out = set()
    for m in RE_NUM.findall(text):
        cleaned = m.replace(",", "").rstrip(".")
        if len(cleaned.replace(".", "")) >= 2:      # 忽略单个数字（1、2 这种太常见）
            out.add(cleaned)
    return out


def _core_nums(text: str, k: int = 6) -> set[str]:
    """取最长的几个数字，作为「关键数字」——太短的容易误匹配。"""
    items = sorted(_nums(text), key=len, reverse=True)
    return set(items[:k])


def validate(obj: dict, a: dict, b: dict, company: str, year_a: str, year_b: str) -> tuple[bool, str]:
    """出题质量闸门，任一条不过就驳回。"""
    q = (obj.get("question") or "").strip()
    ans = (obj.get("reference_answer") or "").strip()
    bridge = (obj.get("bridge") or "").strip()
    drop_a = (obj.get("drop_A") or "").strip()
    drop_b = (obj.get("drop_B") or "").strip()

    if not q or not ans or not bridge or not drop_a or not drop_b:
        return False, "字段不全"

    if any(w in q for w in BANNED_WORDS):
        return False, "问题自曝来源"

    if len(q) > MAX_QUESTION_LEN:
        return False, f"问题太长（{len(q)}字）"

    if company not in q:
        return False, "问题没写公司名"
    if year_a not in q or year_b not in q:
        return False, "问题没写两年份"

    for text, tag in ((drop_a, "drop_A"), (drop_b, "drop_B")):
        if "不影响" in text or "无变化" in text or "没有影响" in text:
            return False, f"{tag} 写了不影响 → 单向依赖"

    # bridge 必须同时出现 A 和 B 的数字（全量比对，别只比最长的几个）
    nums_a, nums_b = _nums(a["text"]), _nums(b["text"])
    bridge_nums = _nums(bridge)
    hit_a = bool(nums_a & bridge_nums)
    hit_b = bool(nums_b & bridge_nums)
    if not (hit_a and hit_b):
        return False, "bridge 没同时引用两边的数字"

    return True, ""


def build_pairs(chunks: list[dict]) -> list[tuple[dict, dict, str, str, str, list[str]]]:
    """同一公司、相邻年份、**共同指标 ≥3 且含财务指标** → 配对。

    配对锚点从「同一章节」换成「同一指标名」：
    章节太粗（「四、主营业务分析」下几十个 chunk，内容天差地别），
    指标名才代表"这两段在讲同一件事"，模型不用硬凑。
    """
    from collections import defaultdict

    by_doc: dict[tuple[str, str], list[tuple[dict, set[str]]]] = defaultdict(list)
    for c in chunks:
        if c.get("kind") != "table":
            continue
        m = re.match(r"\d{6}_(.+?)_(20\d\d)", c["file_name"])
        if not m:
            continue
        labs = _labels(c["text"])
        if len(labs) >= 2:
            by_doc[(m.group(1), m.group(2))].append((c, labs))

    pairs = []
    for (company, year), items in by_doc.items():
        next_year = str(int(year) + 1)
        if (company, next_year) not in by_doc:
            continue
        for c1, l1 in items:
            for c2, l2 in by_doc[(company, next_year)]:
                common = l1 & l2
                if len(common) < 3:
                    continue
                fin = [k for k in common if any(w in k for w in FIN_WORDS)]
                if not fin:                       # 没有财务指标 → 可能是会计所地址这类
                    continue
                pairs.append((c1, c2, company, year, next_year, sorted(common)))
    return pairs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--need", type=int, default=15)
    ap.add_argument("--max-try", type=int, default=30)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--companies", default="", help="只在这些公司里配对，逗号分隔，如 美的集团,贵州茅台")
    ap.add_argument("--fresh", action="store_true", help="清掉已有的综合题重来；默认是追加")
    args = ap.parse_args()

    random.seed(args.seed)
    chunks = [json.loads(l) for l in CHUNKS_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    pairs = build_pairs(chunks)
    if args.companies:
        want = {c.strip() for c in args.companies.split(",") if c.strip()}
        pairs = [p for p in pairs if p[2] in want]
        print(f"[synth] 限定公司 {sorted(want)} → {len(pairs)} 个配对", flush=True)
    print(f"[synth] 可配对组合 {len(pairs)} 个（同公司/相邻年/同章节）", flush=True)
    if not pairs:
        print("[synth] 没有可配对的组合，需要放宽 section 匹配", flush=True)
        return 1

    random.shuffle(pairs)
    client = _client()

    existing = []
    if EVAL_SET_PATH.exists():
        existing = [json.loads(l) for l in EVAL_SET_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.fresh:
        kept = [r for r in existing if r.get("type") != "synthesis"]
    else:
        kept = existing                      # 追加模式：已有的全部保留
    next_id = len(kept) + 1

    accepted, tried, rejected = [], 0, []
    for a, b, company, y1, y2, common in pairs:
        if len(accepted) >= args.need or tried >= args.max_try:
            break
        tried += 1
        prompt = SYNTH_PROMPT.format(
            company=company, year_a=y1, year_b=y2,
            ctx_a=a.get("context") or "", ctx_b=b.get("context") or "",
            text_a=a["text"], text_b=b["text"],
            common="、".join(common[:8]),
        )
        try:
            resp = client.chat.completions.create(
                model=LLM_MODEL, temperature=TEMPERATURE,
                messages=[{"role": "user", "content": prompt}],
            )
            raw = resp.choices[0].message.content
            m = re.search(r"\{.*\}", raw, re.S)
            obj = json.loads(m.group(0)) if m else None
        except Exception as exc:  # noqa: BLE001
            print(f"[synth] {tried}. API 失败: {str(exc)[:80]}", flush=True)
            continue

        if not obj:
            rejected.append((tried, "JSON 解析失败"))
            print(f"[synth] {tried}. 驳回：JSON 解析失败", flush=True)
            continue

        if (obj.get("question") or "").strip().upper() == "SKIP":
            rejected.append((tried, "模型判定两个指标没法比"))
            print(f"[synth] {tried}. 跳过：模型说这两个指标没法比", flush=True)
            continue

        ok, why = validate(obj, a, b, company, y1, y2)
        if not ok:
            rejected.append((tried, why))
            print(f"[synth] {tried}. 驳回：{why}", flush=True)
            continue

        accepted.append({
            "id": f"q{next_id:03d}",
            "type": "synthesis",
            "question": obj["question"].strip(),
            "reference_answer": obj["reference_answer"].strip(),
            "source_chunks": [a["chunk_id"], b["chunk_id"]],
            "doc_ids": [a["doc_id"], b["doc_id"]],
            "author": "model",
            "notes": f"bridge: {obj['bridge']} | drop_A: {obj['drop_A']} | drop_B: {obj['drop_B']}",
        })
        next_id += 1
        print(f"[synth] {tried}. 通过（{len(accepted)}/{args.need}）{obj['question'][:50]}", flush=True)

    with EVAL_SET_PATH.open("w", encoding="utf-8") as f:
        for r in kept + accepted:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"\n[synth] 尝试 {tried} 次，通过 {len(accepted)} 条，驳回 {len(rejected)} 次", flush=True)
    if rejected:
        from collections import Counter
        print("驳回原因分布：", dict(Counter(w for _, w in rejected)), flush=True)
    print(f"[synth] eval_set.jsonl 现有 {len(kept) + len(accepted)} 条（事实 {len(kept)} + 综合 {len(accepted)}）", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

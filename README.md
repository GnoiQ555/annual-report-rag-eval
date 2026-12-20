# PDF → 可评测问答集

把 50 份 A 股年度报告（PDF）变成「可检索问答 + 可量化评测」的小系统。
一个四周内做完的个人作品项目，产出物同时对应两个岗位的能力：

- **AI 评测工程师**：评测集、打分规则、badcase 归因报告
- **AI 数据工程**：PDF 解析、清洗去重、切分入库、一条命令跑通的数据管道

**GitHub 仓库（Private）**：[GnoiQ555/annual-report-rag-eval](https://github.com/GnoiQ555/annual-report-rag-eval)

## 三个关键数字

- **处理规模**：50 份 / 13,930 页 / **50,912 个 chunk**（正文 30,150 + 表格 20,762）
- **效果**：准确率 **75.0%**，召回率@5 **74.0%**（拒答正确率 100%，P95 1861.7ms）
- **改进**：准确率 **61.7% → 75.0%**（+13.3pp），召回@5 52% → 74%，P95 8073.1 → 1861.7ms；代价：幻觉率 5% → 15%

## 现状

选题：**A 股上市公司年度报告**（10 家公司 × 2021–2025 五个财年 = 50 份，巨潮资讯下载）。

| 环节 | 状态 | 实际数字 |
|---|---|---|
| 数据获取 | ✅ | 50 份 PDF，455 MB，`tools/fetch_reports.py` 可复现 |
| 解析 | ✅ | 13,930 页 / 1,494 万字，全部文本型（无扫描件），26 秒 |
| 清洗 | ✅ | 去页眉页脚 / 页码 / 目录点线，合并断行；表格行不合并 |
| 去重 | ✅ | 精确 121 页 + 近似 742 页，重复率 **6.2%** |
| 表格重建 | ✅ | 15,796 张表（`find_tables` 13,967 + 坐标重建 1,829）；211,780 行清洗为 195,991 行 |
| 切分 | ✅ | **50,912** 个 chunk（正文 30,150 + 表格 20,762），平均 465.6 字，章节覆盖 100% |
| 入库 | ✅ | 本地 BGE 中文向量（512 维）；Chroma 优先、探测失败降级 numpy（本机评测走 numpy） |
| 评测集 | ✅ | 60 条（事实 25 / 综合 15 / 长尾 10 / 边界 10），人工编写 20 条 |
| 评测体系 | ✅ | 四维打分 + LLM-as-judge；自动与人工一致率 **94.6%**；基线存档 `outputs/metrics.json` |
| 归因与改进 | ✅ | retrieval 20 / generation 1 / parsing 1 / missing_kb 0 / none 38；改后 准确率 **75.0%** / 召回@5 **74.0%** / 幻觉 **15.0%** / P95 **1861.7ms**；产物 `outputs/w4/` |

完整结果、对比和已知限制见 [outputs/report.md](outputs/report.md)。

## 交付物

| 产物 | 位置 |
|---|---|
| 一页报告 | `outputs/report.md` |
| 基线指标（冻结） | `outputs/metrics.json` |
| 改后指标 + 归因 + 逐条结果 + 改进记录 | `outputs/w4/` |
| GitHub 仓库（Private） | https://github.com/GnoiQ555/annual-report-rag-eval |
| 2 分钟录屏脚本 | `outputs/demo_script.md`（视频待录） |
| 简历三行 | `outputs/resume_bullets.md` |
| 评测集 | `data/eval_set.jsonl` |

## 架构图

```
巨潮资讯（tools/fetch_reports.py）
   │  50 份 PDF / 455 MB / 13,930 页
   ▼
src/parse.py ──▶ src/clean.py ──▶ src/dedup.py
   │               去页眉页脚、合并断行       精确 121 + 近似 742 页去重 6.2%
   │
   ├── tools/rebuild_tables_all.py → clean_tables.py → merge_tables.py
   │        15,796 张表 / 清洗后 195,991 行；表格与正文合并为按页数据
   ▼
src/chunk.py
   │        500 字 / 重叠 50；正文 + 表格单独成块 = 50,912 个 chunk
   ▼
src/index.py ──▶ vector_store/
   │        本地 BGE-small-zh 512 维 ONNX；Chroma 优先，探测失败自动降级 numpy
   ▼
提问 ──▶ src/retrieve.py
   │        年份/公司过滤 → 向量 + BM25 混合打分 → top-5
   │             └─ src/table_fix.py：续表读时补表头；补不到就标「缺表头」
   ▼
src/answer.py
   │        qwen-plus / DeepSeek，temperature=0，prompt v3（固定两行输出）
   ▼
答案：<结论>
依据：<文件名 第X页>
   │
src/evaluate.py / src/evaluate_w4.py
   │        60 条：四维打分 + 召回@5 + P95 + 成本；逐条 error_layer
   ▼
outputs/metrics.json（W3 基线，冻结）  /  outputs/w4/（改后指标 + attribution.csv）
```

## 快速开始

```powershell
# 1. 环境（Python 3.10+）
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

# 2. 密钥和存储
copy .env.example .env          # 填 DEEPSEEK_API_KEY 或 QWEN_API_KEY；本机 VECTOR_BACKEND=numpy

# 3. 数据主链路：解析 → 清洗 → 去重 → 切分 → 入库
python pipeline.py
```

表格重建（W1 补充，目前在 `pipeline.py` 之外单独执行）：

```powershell
python pipeline.py --skip-index      # 先有 deduped 页面数据
python tools/rebuild_tables_all.py   # 全量重建表格，约 60 分钟
python tools/clean_tables.py
python tools/merge_tables.py
python pipeline.py --only chunk      # 用 merged 重切：50,912 块
python pipeline.py --only index
```

问答试一下（Windows PowerShell；本机 Chroma 持久化集合为空，必须强制 numpy）：

```powershell
$env:VECTOR_BACKEND="numpy"
$env:PYTHONIOENCODING="utf-8"
python src/retrieve.py "招商银行2024年年度报告中规定，大额风险暴露是指商业银行对单一客户或一组关联客户超过其一级资本净额多少比例的信用风险暴露？"
python src/answer.py "海康威视2023年与2024年研发投入占营业收入比例的差值是多少个百分点？"
```

复测（产物写在 `outputs/w4/`）：

```powershell
python -m src.evaluate_w4
```

> ⚠️ `python -m src.evaluate` 会写 `outputs/metrics.json`，那是已冻结的 W3 基线；不要直接重跑覆盖。

## 项目结构

```
pdf-qa-eval/
├── data/
│   ├── raw/                  # 50 份原始 PDF（不入 git）
│   ├── processed/            # 逐页文本 / 清洗 / 去重 / 表格 / chunks.jsonl
│   ├── models/               # 本地 BGE 模型（不入 git）
│   └── eval_set.jsonl        # 评测集 60 条（要入 git）
├── src/
│   ├── parse.py / clean.py / dedup.py / chunk.py
│   ├── embed.py / store.py / index.py
│   ├── retrieve.py           # 年份/公司过滤 + 向量/BM25 混合检索
│   ├── table_fix.py          # 续表补表头 / 缺表头提示
│   ├── answer.py             # prompt v3，固定两行输出
│   ├── make_evalset.py / make_synth.py
│   ├── evaluate.py           # W3 基线评测 + judge + 一致率
│   └── evaluate_w4.py        # W4 复测（产物另存 outputs/w4/）
├── tools/
│   ├── fetch_reports.py      # 从巨潮资讯批量下载年报
│   └── rebuild_tables_all.py / clean_tables.py / merge_tables.py  # 表格重建
├── outputs/
│   ├── metrics.json          # W3 基线（冻结）
│   ├── eval_raw.csv          # 基线逐条结果
│   ├── report.md             # 一页报告
│   ├── demo_script.md        # 2 分钟录屏脚本
│   ├── resume_bullets.md     # 简历三行
│   └── w4/                   # 改后指标 + 归因 + 逐条结果 + 改进记录
├── docs/interview/           # 面试问答归档
├── pipeline.py               # parse → clean → dedup → chunk → index
├── config.py                 # 路径、参数、模型（只改这里）
├── requirements.txt
└── README.md
```

## 几个设计取舍

**为什么切分 500 字、重叠 50 字？**
中文年报一段通常 200–500 字，500 字能容下一个完整条款；重叠 50 字是防止一句话被切在两块中间。跑通之前不调参——调参放到后面当消融实验做。

**为什么用本地 BGE 而不是调 API？**
`bge-small-zh-v1.5` 的 ONNX 版本 25 MB，第一次下载后完全离线，3 万条向量在普通笔记本上 20 分钟算完，零成本、可复现。用 API 也可以（`EMBED_BACKEND=api`），但整个项目只能用同一个后端，中途换向量就不可比。

**为什么不用 LangChain？**
切分和检索链路加起来不到 200 行，自己写能讲清每一步在干什么。面试问「为什么这么切」「召回怎么算的」，答得出原理比会调框架值钱。

**为什么向量库会自动降级 numpy？**
Chroma 1.x 的 Rust 后端在部分 Windows 机器上打不开本地 sqlite（`unable to open database file`，换 1.0.20 / 1.5.9 都一样）。本项目做了个统一的存储层：优先 Chroma，探测失败就降到 numpy 暴力检索。3 万条 512 维向量一次矩阵乘法 5 毫秒级，这个数据量下完全够用；数据量再上一个数量级才需要真正的向量库。

**为什么 W4 先改检索，而不换 embedding 或重切 chunk？**
15 条综合题全错在「只按问题里第一个年份过滤」这个逻辑上，不修它换什么模型都没用。再在过滤后的候选块里加 BM25，补向量对数字、指标名不敏感的短板。没有换 embedding、没有重切，是为了让改前改后可比，也避免重算 3 万条向量。

## 踩坑记录

| # | 坑 | 现象 | 处理 / 教训 |
|---|---|---|---|
| 1 | Chroma 的 Rust 后端打不开本地 sqlite | `unable to open database file`，换 1.0.20 / 1.5.9 都一样 | 不再折腾版本；`store.py` 统一降级 numpy，3 万条检索 5ms 级 |
| 2 | Chroma 探测能过但集合是空的 | `src/answer.py` 直接跑召回 0 条 | 评测强制 `VECTOR_BACKEND=numpy`；演示命令也要先设 |
| 3 | 综合题只按问题里第一个年份过滤 | 15 条综合题基线全错，synthesis 召回@5 只有 13.3% | 对比题提取两个年份都放进候选；普通题仍只取第一个年份，避免债券年份干扰 |
| 4 | 只看向量召回，数字/指标名命中不稳 | 50 条有 source 的题只命中 26 条 | 加 BM25（中文字符二元组，权重 0.2），只在过滤后的候选块里算；26/50 → 37/50 |
| 5 | 表格续表缺表头 | q043 source 进了 top-1 还答错；3,636 个表块无表头 | 读时往前找同文档、同章节、同列数的表头；补不到就标「缺表头」；812 个补到、2,824 个加提示 |
| 6 | prompt 越堆规则越差 | v2 准确率 68.3% / 幻觉 18.3%，v4 73.3% / 20.0%，都低于 v3 | 不堆规则；固定「答案/依据」两行、禁止自纠、只做题目明确要求的加减，`max_tokens` 768 |
| 7 | 用 `recall@5=0` 直接判检索失败会误判 | 有的题 source 没进 top-5，等价 chunk 仍答对；judge 有噪声 | 逐条看答案和来源再归因；q005、q009 判对实错，q007 判错实对 |
| 8 | judge 标签和代码不一致 | `evaluate.py` 的 judge 实际用 `LLM_MODEL=qwen-plus`，metrics 标签写 qwen-max | 前后沿用同一个实际 judge，仍可比；标签问题写进已知限制，待修 |
| 9 | 参考答案本身有错 / 口径冲突 | q030 / q031 / q035 / q039 / q043，另有 q007 / q017 / q048 | 不藏，写进已知限制；复测会按错误参考扣分，幻觉率 5% → 15% 含这部分噪声 |
| 10 | 混合检索带来一条回归 | q050 把「一、账面原值」表带进 top-5，长尾准确率 70% → 60% | 记录为已知限制，不为 1 条题回退整个检索升级 |
| 11 | 控制台是 GBK | 中文输出乱码 | 写 UTF-8 文件再读，或设 `PYTHONIOENCODING=utf-8` |

## 已知限制

- **judge 模型标签 bug**：`src/evaluate.py` 的 judge 实际用 qwen-plus，metrics 的 `scored_by` / `judge_model` 标签写的是 qwen-max；基线和改后同口径，仍可比，但标签要修。
- **几条参考答案 / 口径问题**：q007 参考答案被切分截断、q017 金标日期错、q048 题干口径错；q030 混用母公司 2023 + 合并 2024、q031 91,920 vs 91,840、q035 万元 vs 百万元、q039 千元→万元换算错、q043 题干金额口径歧义。
- **q050 回归**：唯一改后退化的长尾题；混合检索把「账面原值」表带进 top-5。
- **幻觉率 5% → 15%**：综合题开始作答后 `faithfulness=0` 从 0/15 变为 6/15，其中 3 条与参考 / 口径冲突有关。
- **解析残留**：紫金矿业 2022 部分页字体乱码；表格空单元格无占位符、脚注未挂到正文、个别公司名被换行拆开；2,824 个续表块仍只能标「缺表头」。

完整列表见 [outputs/report.md](outputs/report.md) 第 5 节。

## 完成判定

- [ ] `python pipeline.py` 一条命令跑通全流程 —— 数据主链路分段已验证；表格重建在 `tools/` 单独步骤，尚未做一次连续全流程复验
- [x] ≥2000 个 chunk，元数据完整（来源文件、页码、章节）—— 实际 50,912 个（正文 30,150 + 表格 20,762），章节覆盖率 100%
- [x] 60 条评测集，其中 ≥20 条是人工编写 —— 60 条，人工 20 条
- [x] 四维分数 + 召回率@5 + P95 延迟 + 单次成本 —— 改后 75.0% / 忠实度 85% / 拒答 100% / 召回@5 74.0%，P95 1861.7ms，0.00182 元/次
- [x] 有归因分布，有改前改后对比 —— retrieval 20 / generation 1 / parsing 1 / missing_kb 0 / none 38；61.7% → 75.0%
- [x] GitHub 可访问 —— 私库已建并 push，`main` + tags `w3-eval` / `w4-done` 已上线
- [x] 一页报告 —— `outputs/report.md`
- [ ] 2 分钟录屏 —— 脚本已写 `outputs/demo_script.md`，成片待录

## 硬约束

- **四周做完，不接受延期**。到点就停，没做完的写进「后续计划」
- 只用免费或极低成本工具
- 不做 Web 前端、不做多用户、不做权限
- 不碰扫描件 PDF（OCR 会吃掉两周）
- 所有产物必须能在一台普通笔记本上重跑

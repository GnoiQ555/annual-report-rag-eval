# 任务清单

勾选式清单。每完成一项打 `[x]`，并在后面补实际数字。

## W0 选题与骨架

- [x] 确定领域：**A 股上市公司年度报告**（10 家 × 2021–2025 = 50 份）
- [x] 下载 50 份文本型 PDF，放入 `data/raw/`（脚本 `tools/fetch_reports.py`，巨潮资讯）
- [x] 抽查：全部是文本型，每页中位数约 1000 字，无扫描件
- [ ] 建 GitHub 私有仓库，push 空骨架（**本机没装 git**，待办）
- [ ] 申请 DeepSeek API Key，写入 `.env`（**当前卡在这里**）
- [x] 依赖装通：Python 3.14 + venv，pymupdf / chromadb / onnxruntime 全部 import 正常
- [x] 写 `.gitignore`（raw/、.env、chroma 目录、models、venv）

## W1 数据管道

- [x] `src/parse.py`：50 份全部跑通，失败 0 份，13,930 页 / 1,494 万字，27 秒
- [x] 失败 PDF 处理完（失败数：0 份，最终成功：50 份）
- [x] `src/clean.py`：去页眉页脚、合并断行、统一标点；表格行单独保护
- [x] `src/dedup.py`：精确哈希 + MinHash，输出重复率 **6.2%**（精确 121 页 + 近似 742 页）
- [x] `src/chunk.py`：切分 500/50，产出 chunks **30,150** 条，平均 428 字
- [x] 元数据齐全（30,150 条全部有 doc_id / page / section / file_name，章节覆盖率 100%）
- [x] `src/index.py`：写入向量库，检索验证能召回
- [x] `pipeline.py` 分段全跑通（`--skip-index` 数据段 + `--only index` 入库段），待一次连续跑全流程确认
- [ ] 打 tag `w1-pipeline`（需要先装 git）

### W1 补充（第 1 项验收中发现，待用户决定是否动手）

- [ ] **空单元格占位**：表格里的空列保留成 `-`，否则「这列是空的」和「这列没解析出来」分不清
- [ ] **脚注归属**：页尾脚注（如招行 p50 的脚注 10、11）挂到对应正文段，不要孤立在页尾——问「名单制行业包括哪几个」的答案其实在脚注里

## W2 评测集

- [x] `src/make_evalset.py`：事实型 25 条（prompt 强制带公司+年份+单位）
- [x] 综合型 15 条：`src/make_synth.py`，配对锚点从「同章节」改成「同指标名」，含删段检验
- [x] 人工编写 10 条边界型（全库关键词验证 0 次命中）
- [x] 人工编写 10 条长尾型（表格数字，答案已校验能在原文找到）
- [x] 全部标注 reference_answer 和 source_chunks
- [x] 统计：事实 25 / 综合 15 / 边界 10 / 长尾 10，**人工 20 条**
- [x] 逐条自检：长尾 10 条答案数字全部命中原文
- [ ] 打 tag `w2-evalset`（需要先装 git）

## W3 评测体系

- [x] `src/retrieve.py` + `src/answer.py`：单条跑通（qwen-plus，60 条全部成功，0 报错）
- [x] `src/evaluate.py`：60 条全量跑完，无中断（约 4 分钟）
- [x] 人工评 60 条（accuracy / faithfulness / refusal）→ 另一 AI 按盲评要求填 `outputs/human_score.csv`，60 行全填
- [x] 写 LLM-as-judge 脚本，自动评一遍（qwen-max，v3 规则 + 数字级兜底）
- [x] 对比人工与自动评分的一致率：**94.6%**（准确性 93.3% / 忠实度 95.0% / 拒答 100%；kappa 0.864 / 0.0(退化) / 1.0）→ `outputs/judge_agreement.json`
- [x] 计算全部指标，写入 `outputs/metrics.json`
- [x] **记录基线**（改前，自动评口径）：准确率 61.7%，召回率@5 52%，幻觉率 5.0%，拒答正确率 100%（人工评准确率同为 61.7%，幻觉 0%）
- [x] 打 tag `w3-eval`（git 2.56.1 已装，本地仓库 commit + tag 已打）

## W4 归因与作品化

- [ ] 逐条填 `error_layer`，统计分布：retrieval __ / generation __ / missing_kb __ / parsing __
- [ ] 针对占比最高的 3 类各做一次修复（改切分/改 prompt/补解析）
- [ ] 复测，记录改后指标：准确率 ____% → ____%
- [ ] `outputs/report.md` 一页报告写完
- [ ] README 补架构图 + 三个指标 + 踩坑记录
- [ ] 录 2 分钟视频（能答 / 该拒答 / 一次归因展示）
- [ ] 简历三行写好并替换真实数字
- [ ] 打 tag `w4-done`

## 每周复盘（各写三行）

| 周 | 做完了什么 | 卡在哪 | 下周调整 |
|---|---|---|---|
| W1 | 50 份年报解析入库，30,150 个 chunk，重复率 6.2% | Chroma 的 Rust 后端打不开本地 sqlite，加了 numpy 降级；DeepSeek Key 还没申请 | 先要 Key，再批量造评测集 |
| W2 | | | |
| W3 | | | |
| W4 | | | |

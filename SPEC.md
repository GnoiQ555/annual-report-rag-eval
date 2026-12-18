# 技术规格

## 技术栈（已定，不要更换）

| 环节 | 选型 | 理由 |
|---|---|---|
| PDF 解析 | PyMuPDF（`fitz`）+ pdfplumber 补表格 | 快、免费、文本型 PDF 够用 |
| 清洗去重 | 自写正则 + `datasketch`（SimHash/MinHash） | 不需要大数据框架 |
| 切分 | 自写（标题优先 + 长度兜底），不引入 LangChain | 少一层依赖，面试能讲清原理 |
| 向量库 | **Chroma（本地持久化）** | 零成本、零运维，别上 Milvus |
| Embedding | 通义/BGE/OpenAI 任一，**全程只用一个** | 中途换模型会导致结果不可比 |
| 生成模型 | DeepSeek（主）+ 一家备用 | 便宜，适合跑 60 条批测 |
| 评测 | 自写脚本 + LLM-as-judge | 不依赖商业评测平台 |
| 环境 | Python 3.10+，venv | — |

**明确不做**：Web 前端、Docker、数据库服务、多用户、鉴权、并发压测。

## 目录结构

```
pdf-qa-eval/
├── data/
│   ├── raw/                    # 原始 PDF（不入 git）
│   ├── processed/
│   │   ├── text/               # 每份 PDF 的清洗后文本
│   │   ├── chunks.jsonl        # 切分结果
│   │   └── dedup_report.json   # 去重统计
│   └── eval_set.jsonl          # 评测集（要入 git）
├── src/
│   ├── parse.py                # PDF → 文本
│   ├── clean.py                # 清洗
│   ├── dedup.py                # 去重
│   ├── chunk.py                # 切分 + 元数据
│   ├── index.py                # 入 Chroma
│   ├── retrieve.py             # 检索
│   ├── answer.py               # 生成答案
│   ├── make_evalset.py         # 造评测集
│   ├── evaluate.py             # 打分 + 指标
│   └── report.py               # 生成报告
├── outputs/
│   ├── eval_raw.csv            # 每条结果
│   ├── metrics.json            # 汇总指标
│   └── report.md               # 一页报告
├── pipeline.py                 # 一键入口
├── config.py                   # 路径、参数、模型名
├── .env.example
├── requirements.txt
└── README.md
```

## 数据格式

### chunks.jsonl（每行一个 chunk）

```json
{
  "chunk_id": "doc01_p003_c002",
  "doc_id": "doc01",
  "file_name": "GB-XXXXX.pdf",
  "page": 3,
  "section": "4.2 技术要求",
  "text": "……",
  "char_len": 512,
  "hash": "sha1..."
}
```

`chunk_id` 命名规则：`{doc_id}_p{页码三位}_c{页内序号三位}`，全局唯一，可反查原文。

### eval_set.jsonl（每行一条测试题）

```json
{
  "id": "q001",
  "type": "fact",
  "question": "……",
  "reference_answer": "……",
  "source_chunks": ["doc01_p003_c002"],
  "doc_ids": ["doc01"],
  "author": "model",
  "notes": ""
}
```

`type` 取值：`fact` / `synthesis` / `boundary` / `longtail`
`author` 取值：`model` / `human`
`boundary` 类型的 `source_chunks` 可为空，`reference_answer` 写「文档未提及」。

### eval_raw.csv 列

`id, type, question, answer, retrieved_chunk_ids, accuracy(0/1/2), faithfulness(0/1), refusal_correct(0/1), recall_at5(0/1), latency_ms, input_tokens, output_tokens, error_layer`

`error_layer` 取值：`retrieval` / `generation` / `missing_kb` / `parsing` / `none`

## 评测集出题判据

一条题能不能收，按下面四条过；过不了就换素材，**不要凑数**。

| 收 | 理由 |
|---|---|
| 答案能在一小段原文里找到依据（脚注也算） | 否则没法标参考答案、没法校验 |
| 对错边界清楚，能判 0/1/2 | 「名单制行业有 14 个」是二值；「行业结构是否健康」没法判 |
| 模型不容易靠常识蒙对 | 年报内部口径（名单制行业数量、口径调整说明）才是好题 |
| 口径写死公司和年份 | 不然模型答相邻年份的数字也算对，评分失真 |

| 不收 | 理由 |
|---|---|
| 同一问题有多个合理解释（合并口径 / 母公司口径都能圆） | 参考答案不唯一 |
| 必须靠猜表格列关系才能答（如「第 4 列那个数是多少」） | 归「解析问题」素材，不放进事实型 |
| 原文抽取本身不可靠、又没法交叉验证 | 考的是解析质量，不是模型能力 |

**机器校验（每条题都要过）**：题里必须带 `source_chunks`，校验时用程序检查参考答案里的关键数字 / 关键词能不能在 `source_chunks` 的原文里找到。找不到就退回重写，不许人工「看着像」放行。

表格数字类（长尾型）只占 10 条，不是主力，所以判据不用卡到极严——收错的成本是换一条题。

## 指标定义

| 指标 | 公式 |
|---|---|
| 准确率 | (完全对数 + 0.5 × 部分对数) / 总条数 |
| 幻觉率 | faithfulness=0 的条数 / 总条数 |
| 拒答正确率 | 边界题中 refusal_correct=1 的条数 / 边界题总数 |
| 召回率@5 | recall_at5=1 的条数 / 有 source_chunks 的条数 |
| P95 延迟 | latency_ms 的第 95 百分位 |
| 单次成本 | (input_tokens × 单价 + output_tokens × 单价) 的均值 |

**基线要求**：第一次全量评测必须原样记录，不许改完再补，这是「改前」数据。

## 参数约定

| 参数 | 值 |
|---|---|
| chunk 大小 | 500 字（中文按字符） |
| chunk 重叠 | 50 字 |
| 检索 top-k | 5 |
| 生成温度 | 0（保证可复现） |
| 评测条数 | 60 |

跑通之前不要改这些值。改参数必须在报告里单独说明「这是一次消融实验」。

## 提交规范

- `data/raw/`、`.env`、Chroma 持久化目录加入 `.gitignore`
- 提交信息用中文：`feat: 完成 PDF 解析`、`fix: 修正表格提取`
- 每个阶段结束打一个 tag：`w1-pipeline`、`w2-evalset`、`w3-eval`、`w4-done`

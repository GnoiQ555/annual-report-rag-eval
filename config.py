"""全局配置：路径、参数、模型。

只改这一个文件就能调参；参数含义见 SPEC.md「参数约定」。
"""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent

# 先读 .env，下面才能拿到 key
load_dotenv(ROOT / ".env")

# ---------- 路径 ----------
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"                     # 原始 PDF
PROCESSED_DIR = DATA_DIR / "processed"
TEXT_DIR = PROCESSED_DIR / "text"              # 解析结果（按页）
CLEAN_DIR = PROCESSED_DIR / "clean"            # 清洗后
DEDUP_DIR = PROCESSED_DIR / "deduped"          # 去重后
MERGED_DIR = PROCESSED_DIR / "merged"          # 去重后 + 表格 markdown（chunk 优先读这里）
TABLES_DIR = PROCESSED_DIR / "tables"          # 表格重建结果
TABLES_CLEAN_DIR = PROCESSED_DIR / "tables_clean"  # 表格清洗结果
MODELS_DIR = DATA_DIR / "models"               # 本地 embedding 模型
CHUNKS_PATH = PROCESSED_DIR / "chunks.jsonl"
PARSE_REPORT = PROCESSED_DIR / "parse_report.json"
DEDUP_REPORT = PROCESSED_DIR / "dedup_report.json"
CHUNK_REPORT = PROCESSED_DIR / "chunk_report.json"
EVAL_SET_PATH = DATA_DIR / "eval_set.jsonl"
OUTPUTS_DIR = ROOT / "outputs"
CHROMA_DIR = ROOT / "chroma_db"

# ---------- 参数（别乱动，见 SPEC「参数约定」） ----------
CHUNK_SIZE = 500          # 每个 chunk 的目标字符数
CHUNK_OVERLAP = 50        # 相邻 chunk 的重叠字符数
MIN_CHUNK_CHARS = 80      # 比这短的碎片直接丢
TOP_K = 5                 # 检索取前 5
TEMPERATURE = 0.0         # 生成温度固定 0，保证可复现

# ---------- Embedding ----------
# backend: local_bge（本地 BGE 小模型，免费离线） / api（OpenAI 兼容的 embedding 接口）
EMBED_BACKEND = (os.getenv("EMBED_BACKEND") or "local_bge").strip()
EMBED_MODEL = (os.getenv("EMBED_MODEL") or "Xenova/bge-small-zh-v1.5").strip()
EMBED_DIM = int(os.getenv("EMBED_DIM") or 512)
EMBED_BASE_URL = (os.getenv("EMBED_BASE_URL") or "").strip()
EMBED_API_KEY = (os.getenv("EMBED_API_KEY") or "").strip()
# 集合名带上 backend，换 embedding 不会污染旧向量
COLLECTION_NAME = f"annual_reports_{EMBED_BACKEND}"

# ---------- 生成 ----------
DEEPSEEK_API_KEY = (os.getenv("DEEPSEEK_API_KEY") or "").strip()
DEEPSEEK_BASE_URL = (os.getenv("DEEPSEEK_BASE_URL") or "https://api.deepseek.com").strip()
DEEPSEEK_MODEL = (os.getenv("DEEPSEEK_MODEL") or "deepseek-chat").strip()

# 千问（阿里云百炼 DashScope 的 OpenAI 兼容接口）
QWEN_API_KEY = (os.getenv("QWEN_API_KEY") or "").strip()
QWEN_BASE_URL = (os.getenv("QWEN_BASE_URL") or "https://dashscope.aliyuncs.com/compatible-mode/v1").strip()
QWEN_MODEL = (os.getenv("QWEN_MODEL") or "qwen-plus").strip()

BACKUP_API_KEY = (os.getenv("BACKUP_API_KEY") or "").strip()
BACKUP_BASE_URL = (os.getenv("BACKUP_BASE_URL") or "").strip()
BACKUP_MODEL = (os.getenv("BACKUP_MODEL") or "").strip()

# 用哪家：deepseek / qwen（也可以填 auto = 谁有 key 用谁）
LLM_PROVIDER = (os.getenv("LLM_PROVIDER") or "auto").strip().lower()


def _pick_llm() -> tuple[str, str, str, str]:
    """返回 (provider, base_url, api_key, model)。

    优先级：显式指定的 provider > 有 key 的那家 > 空。
    """
    if LLM_PROVIDER == "deepseek" or (LLM_PROVIDER == "auto" and DEEPSEEK_API_KEY):
        return "deepseek", DEEPSEEK_BASE_URL, DEEPSEEK_API_KEY, DEEPSEEK_MODEL
    if LLM_PROVIDER == "qwen" or (LLM_PROVIDER == "auto" and QWEN_API_KEY):
        return "qwen", QWEN_BASE_URL, QWEN_API_KEY, QWEN_MODEL
    return LLM_PROVIDER, DEEPSEEK_BASE_URL, "", DEEPSEEK_MODEL


LLM_NAME, LLM_BASE_URL, LLM_API_KEY, LLM_MODEL = _pick_llm()


def ensure_dirs() -> None:
    """跑之前把需要的目录都建出来。"""
    for d in (RAW_DIR, PROCESSED_DIR, TEXT_DIR, CLEAN_DIR, DEDUP_DIR, MODELS_DIR, OUTPUTS_DIR):
        d.mkdir(parents=True, exist_ok=True)

"""入库：把 chunks.jsonl 里的文本算成向量，写进向量库。

向量库的实现在 src/store.py（Chroma 优先，跑不起来自动降级 numpy）。
重复运行会重建库，保证「一条命令从头跑到尾」是幂等的。
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import CHUNKS_PATH
from src.embed import get_embedder
from src.store import get_store

EMBED_BATCH = 32   # 一次算多少条向量
ADD_BATCH = 256    # 一次写多少条进库


def load_chunks(path: Path = CHUNKS_PATH) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(f"{path} 不存在，先跑 chunk")
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def text_for_embedding(c: dict) -> str:
    """喂给 embedding 的文本 = 上下文（公司+年份+章节）+ 正文。

    表格块尤其需要这一行：markdown 表格里只有「营业收入 | 339,123」，
    没有公司名和年份，不加前缀根本检索不到「招商银行2023年营业收入」的问题。
    """
    context = c.get("context") or ""
    return f"{context}\n{c['text']}" if context else c["text"]


def run(limit: int | None = None) -> dict:
    chunks = load_chunks()
    if limit:
        chunks = chunks[:limit]
    if not chunks:
        print("[index] chunks.jsonl 是空的", flush=True)
        return {}

    store = get_store()
    embedder = get_embedder()
    print(f"[index] 向量库 {store.name}，embedding {embedder.name}，共 {len(chunks)} 个 chunk", flush=True)

    t0 = time.time()
    for start in range(0, len(chunks), ADD_BATCH):
        batch = chunks[start : start + ADD_BATCH]
        vecs = embedder.encode([text_for_embedding(c) for c in batch], batch_size=EMBED_BATCH)
        store.add(
            ids=[c["chunk_id"] for c in batch],
            documents=[c["text"] for c in batch],
            embeddings=vecs,
            metadatas=[
                {
                    "doc_id": c["doc_id"],
                    "file_name": c["file_name"],
                    "page": c["page"],
                    "section": c["section"] or "",
                }
                for c in batch
            ],
        )
        done = min(start + ADD_BATCH, len(chunks))
        rate = done / max(time.time() - t0, 1e-6)
        print(f"[index] {done}/{len(chunks)}  {rate:.0f} 块/秒", flush=True)

    store.flush()
    stats = {
        "store": store.name,
        "embedder": embedder.name,
        "chunks": store.count(),
        "seconds": round(time.time() - t0, 1),
    }
    print(f"[index] 完成：{stats['chunks']} 条进库，耗时 {stats['seconds']}s", flush=True)
    return stats


if __name__ == "__main__":
    run(limit=int(sys.argv[1]) if len(sys.argv) > 1 else None)

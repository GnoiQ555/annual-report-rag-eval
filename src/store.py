"""向量存储：优先级 Chroma，本机跑不起来就自动降级成 numpy 暴力检索。

为什么要这一层：Chroma 1.x 的 Rust 后端在部分 Windows 机器上打不开本地 sqlite
（报 `unable to open database file`，换 1.0.20 / 1.5.9 都一样），
所以留了一个零依赖的 numpy 实现——30k 条 512 维向量，一次矩阵乘法就能排完，
单次检索 5 毫秒级，这个数据量下完全够用。

用 .env 的 VECTOR_BACKEND 控制：auto（默认，先试 Chroma）/ chroma / numpy。
两个后端对外接口一致，上层 index.py / retrieve.py 不用改。
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from config import CHROMA_DIR, COLLECTION_NAME

BACKEND = os.getenv("VECTOR_BACKEND", "auto").strip().lower() or "auto"
NUMPY_DIR = CHROMA_DIR.parent / "vector_store"
VECTORS_PATH = NUMPY_DIR / "vectors.npy"
META_PATH = NUMPY_DIR / "meta.jsonl"


class BaseStore:
    name = "base"

    def add(self, ids, documents, metadatas, embeddings) -> None: ...
    def flush(self) -> None: ...
    def count(self) -> int: ...
    def doc_ids(self) -> list[str]: ...
    def search(self, vector: list[float], top_k: int, allowed: set[str] | None = None) -> list[dict]: ...


class NumpyStore(BaseStore):
    """把向量存成 .npy，检索就是一次矩阵乘法。数据量大到几十万条时再换回 Chroma。"""

    name = "numpy"

    def __init__(self) -> None:
        self.reset()
        NUMPY_DIR.mkdir(parents=True, exist_ok=True)

    def reset(self) -> None:
        self._ids: list[str] = []
        self._docs: list[str] = []
        self._metas: list[dict] = []
        self._vecs = np.zeros((0, 0), dtype=np.float32)
        self._loaded = False

    def add(self, ids, documents, metadatas, embeddings) -> None:
        arr = np.asarray(embeddings, dtype=np.float32)
        self._vecs = arr if self._vecs.size == 0 else np.vstack([self._vecs, arr])
        self._ids.extend(ids)
        self._docs.extend(documents)
        self._metas.extend(metadatas)

    def flush(self) -> None:
        np.save(VECTORS_PATH, self._vecs)
        with META_PATH.open("w", encoding="utf-8") as f:
            for i, cid in enumerate(self._ids):
                f.write(
                    json.dumps(
                        {"id": cid, "document": self._docs[i], "metadata": self._metas[i]},
                        ensure_ascii=False,
                    )
                    + "\n"
                )

    def count(self) -> int:
        if self._ids:
            return len(self._ids)
        self._lazy_load()
        return len(self._ids)

    def _lazy_load(self) -> None:
        if self._loaded or self._ids:
            return
        if not (VECTORS_PATH.exists() and META_PATH.exists()):
            self._loaded = True
            return
        self._vecs = np.load(VECTORS_PATH)
        with META_PATH.open(encoding="utf-8") as f:
            rows = [json.loads(line) for line in f if line.strip()]
        self._ids = [r["id"] for r in rows]
        self._docs = [r["document"] for r in rows]
        self._metas = [r["metadata"] for r in rows]
        self._loaded = True

    def doc_ids(self) -> list[str]:
        self._lazy_load()
        return sorted({m["doc_id"] for m in self._metas})

    def search(self, vector, top_k: int, allowed: set[str] | None = None) -> list[dict]:
        self._lazy_load()
        if not len(self._ids):
            return []
        q = np.asarray(vector, dtype=np.float32)
        q = q / (np.linalg.norm(q) + 1e-9)
        scores = self._vecs @ q          # 向量都已归一化，点积就是余弦相似度
        if allowed:
            mask = np.array([m["doc_id"] in allowed for m in self._metas])
            if mask.any():
                scores = np.where(mask, scores, np.float32(-2.0))
        k = min(top_k, len(scores))
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top])]
        top = [i for i in top if scores[i] > -1.5]      # 过滤被屏蔽的
        return [
            {
                "chunk_id": self._ids[i],
                "text": self._docs[i],
                "score": round(float(scores[i]), 4),
                **self._metas[i],
            }
            for i in top
        ]


class ChromaStore(BaseStore):
    name = "chroma"

    def __init__(self) -> None:
        import chromadb

        self.client = chromadb.PersistentClient(path=str(CHROMA_DIR))
        try:
            self.client.delete_collection(COLLECTION_NAME)
        except Exception:  # noqa: BLE001  第一次跑没有旧集合
            pass
        self.col = self.client.create_collection(COLLECTION_NAME, metadata={"hnsw:space": "cosine"})

    def add(self, ids, documents, metadatas, embeddings) -> None:
        self.col.add(ids=ids, documents=documents, metadatas=metadatas, embeddings=embeddings)

    def flush(self) -> None:
        pass

    def count(self) -> int:
        return self.col.count()

    def doc_ids(self) -> list[str]:
        got = self.col.get(include=["metadatas"])
        return sorted({m["doc_id"] for m in got["metadatas"] if m and "doc_id" in m})

    def search(self, vector, top_k: int, allowed: set[str] | None = None) -> list[dict]:
        where = {"doc_id": {"$in": sorted(allowed)}} if allowed else None
        res = self.col.query(query_embeddings=[vector], n_results=top_k, where=where)
        return [
            {
                "chunk_id": cid,
                "text": doc,
                "score": round(1 - dist, 4),
                **meta,
            }
            for cid, doc, meta, dist in zip(
                res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0]
            )
        ]


def _chroma_works() -> bool:
    """真跑一次，能开库才算能用——只 import 看不出来。"""
    probe = CHROMA_DIR / "_probe"
    try:
        import chromadb

        client = chromadb.PersistentClient(path=str(probe))
        col = client.create_collection("probe", metadata={"hnsw:space": "cosine"})
        col.add(ids=["x"], documents=["x"], embeddings=[[0.1, 0.2]])
        client.delete_collection("probe")
        return True
    except Exception as exc:  # noqa: BLE001
        print(f"[store] Chroma 不可用（{str(exc)[:80]}），改用 numpy 向量存储", flush=True)
        return False
    finally:
        import shutil

        shutil.rmtree(probe, ignore_errors=True)


def get_store(reset: bool = True) -> BaseStore:
    if BACKEND == "numpy":
        return NumpyStore()
    if BACKEND == "chroma":
        return ChromaStore()
    # auto：先试 Chroma，不行就降级
    if _chroma_works():
        return ChromaStore()
    return NumpyStore()

"""Embedding：把文字变成向量。

两种后端，用 .env 里的 EMBED_BACKEND 切换：
- local_bge（默认）：本地跑 BGE-small-zh ONNX 模型，免费、离线、不用 API Key
- api：调任意 OpenAI 兼容的 /embeddings 接口（通义、硅基流动、OpenAI…）

两边接口一样，都是 embedder.encode(list[str]) -> list[list[float]]。
注意：整个项目只能用同一个后端，换了向量就不可比（见 SPEC.md）。
"""
from __future__ import annotations

import json
import os
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from config import (
    EMBED_API_KEY,
    EMBED_BACKEND,
    EMBED_BASE_URL,
    EMBED_DIM,
    EMBED_MODEL,
    MODELS_DIR,
)

# BGE 官方建议：查句子（query）时加一句指令，文档（passage）不加
QUERY_PREFIX = "为这个句子生成表示以用于检索相关文章："
HF_ENDPOINT = os.getenv("HF_ENDPOINT", "https://hf-mirror.com").rstrip("/")


class BaseEmbedder:
    name = "base"
    dim = EMBED_DIM

    def encode(self, texts: list[str], batch_size: int = 32, show_progress: bool = False) -> list[list[float]]:
        raise NotImplementedError

    def encode_queries(self, texts: list[str]) -> list[list[float]]:
        return self.encode([QUERY_PREFIX + t for t in texts])


class LocalBgeEmbedder(BaseEmbedder):
    """本地 ONNX 版 BGE（默认 Xenova/bge-small-zh-v1.5，512 维）。

    第一次用会从镜像站下 ~25MB 模型到 data/models/，之后离线可用。
    """

    FILES = ["onnx/model_quantized.onnx", "tokenizer.json", "config.json"]

    def __init__(self, model_id: str = EMBED_MODEL):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self.name = f"local_bge:{model_id}"
        self.dir = MODELS_DIR / model_id.replace("/", "__")
        self.dir.mkdir(parents=True, exist_ok=True)
        self._download(model_id)

        self.tok = Tokenizer.from_file(str(self.dir / "tokenizer.json"))
        self.tok.enable_truncation(max_length=512)
        self.tok.enable_padding(pad_id=0, pad_token="[PAD]")

        so = ort.SessionOptions()
        so.log_severity_level = 3
        # 吃满所有核，CPU 上算 3 万条向量快很多（默认只用一半线程）
        so.intra_op_num_threads = os.cpu_count() or 4
        so.inter_op_num_threads = 1
        self.sess = ort.InferenceSession(
            str(self.dir / "onnx" / "model_quantized.onnx"),
            sess_options=so,
            providers=["CPUExecutionProvider"],
        )
        self.input_names = {i.name for i in self.sess.get_inputs()}

    def _download(self, model_id: str) -> None:
        for rel in self.FILES:
            dest = self.dir / rel
            if dest.exists() and dest.stat().st_size > 1024:
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            url = f"{HF_ENDPOINT}/{model_id}/resolve/main/{rel}"
            print(f"[embed] 下载模型文件 {rel} …", flush=True)
            t0 = time.time()
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 pdf-qa-eval"})
                with urllib.request.urlopen(req, timeout=120) as r, dest.open("wb") as f:
                    f.write(r.read())
            except Exception as exc:  # noqa: BLE001
                raise RuntimeError(
                    f"下载 {url} 失败：{exc}\n"
                    "可以手动下到 {dest}，或把 .env 的 EMBED_BACKEND 改成 api"
                ) from exc
            print(f"[embed]   {dest.stat().st_size/1024/1024:.1f}MB，{time.time()-t0:.1f}s", flush=True)

    def encode(self, texts: list[str], batch_size: int = 32, show_progress: bool = False) -> list[list[float]]:
        out: list[np.ndarray] = []
        total = len(texts)
        for i in range(0, total, batch_size):
            batch = texts[i : i + batch_size]
            enc = self.tok.encode_batch(batch)
            ids = np.array([e.ids for e in enc], dtype=np.int64)
            mask = np.array([e.attention_mask for e in enc], dtype=np.int64)
            feed = {"input_ids": ids, "attention_mask": mask}
            if "token_type_ids" in self.input_names:
                feed["token_type_ids"] = np.zeros_like(ids)
            hidden = self.sess.run(None, feed)[0]      # (batch, seq, dim)
            cls = hidden[:, 0, :]                       # BGE 用第一个 token 做池化
            norm = np.linalg.norm(cls, axis=1, keepdims=True) + 1e-9
            out.append(cls / norm)
            if show_progress and (i // batch_size) % 20 == 0:
                print(f"[embed] {min(i+batch_size, total)}/{total}", flush=True)
        vecs = np.vstack(out) if out else np.zeros((0, EMBED_DIM), dtype=np.float32)
        self.dim = int(vecs.shape[1])
        return vecs.tolist()


class ApiEmbedder(BaseEmbedder):
    """OpenAI 兼容的 embedding 接口（通义 DashScope / 硅基流动 / OpenAI 都能用）。"""

    def __init__(self) -> None:
        from openai import OpenAI

        if not (EMBED_BASE_URL and EMBED_API_KEY):
            raise RuntimeError("EMBED_BACKEND=api 时，.env 里必须填 EMBED_BASE_URL 和 EMBED_API_KEY")
        self.name = f"api:{EMBED_MODEL}"
        self.client = OpenAI(base_url=EMBED_BASE_URL, api_key=EMBED_API_KEY)
        self.model = EMBED_MODEL
        self._dim: int | None = None

    def encode(self, texts: list[str], batch_size: int = 16, show_progress: bool = False) -> list[list[float]]:
        out: list[list[float]] = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            resp = self.client.embeddings.create(model=self.model, input=batch)
            out.extend(d.embedding for d in resp.data)
            if show_progress:
                print(f"[embed] {min(i+batch_size, len(texts))}/{len(texts)}", flush=True)
            time.sleep(0.05)
        if out and self._dim is None:
            self._dim = len(out[0])
            self.dim = self._dim
        return out


def get_embedder() -> BaseEmbedder:
    backend = EMBED_BACKEND.lower()
    if backend == "api":
        return ApiEmbedder()
    return LocalBgeEmbedder()


if __name__ == "__main__":
    # 手动试一下：python src/embed.py
    e = get_embedder()
    vecs = e.encode(["贵州茅台2024年营业收入是多少？", "公司2024年度实现营业总收入"])
    import math

    def cos(a, b):
        return sum(x * y for x, y in zip(a, b)) / (math.dist([0] * len(a), a) * math.dist([0] * len(b), b))

    print("backend:", e.name, "dim:", len(vecs[0]), "cos:", round(cos(vecs[0], vecs[1]), 4))

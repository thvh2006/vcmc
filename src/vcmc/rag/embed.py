"""v7: local multilingual embeddings (intfloat/multilingual-e5-small, MIT) via ONNX Runtime. No API calls.
Run `python -m vcmc.rag.embed` to download and verify the model files (about 490 MB)."""
from __future__ import annotations

import hashlib
import urllib.request
from functools import lru_cache

import numpy as np

from vcmc.config import ROOT, load_config


def model_dir(cfg: dict | None = None):
    cfg = cfg or load_config()
    return ROOT / cfg["data"]["raw_dir"] / cfg["embeddings"]["dir"]


def available(cfg: dict | None = None) -> bool:
    cfg = cfg or load_config()
    return all((model_dir(cfg) / f).exists() for f in cfg["embeddings"]["files"])


def download(cfg: dict | None = None, force: bool = False):
    cfg = cfg or load_config()
    d = model_dir(cfg)
    d.mkdir(parents=True, exist_ok=True)
    for name, spec in cfg["embeddings"]["files"].items():
        p = d / name
        if force or not p.exists():
            urllib.request.urlretrieve(spec["url"], p)
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                h.update(block)
        if h.hexdigest() != spec["sha256"]:
            raise ValueError(f"embedding file checksum mismatch: {name}")
    return d


class Embedder:
    """e5 convention: 'query: ...' for questions, 'passage: ...' for documents; mean pooling; L2-normalised."""

    def __init__(self, cfg: dict | None = None):
        import onnxruntime as ort
        from tokenizers import Tokenizer
        cfg = cfg or load_config()
        d = model_dir(cfg)
        self.tok = Tokenizer.from_file(str(d / "tokenizer.json"))
        self.tok.enable_truncation(cfg["embeddings"]["max_tokens"])
        self.tok.enable_padding()
        so = ort.SessionOptions()
        so.intra_op_num_threads = 4
        self.sess = ort.InferenceSession(str(d / "model.onnx"), so, providers=["CPUExecutionProvider"])

    def _embed(self, texts: list[str], batch: int = 16) -> np.ndarray:
        out = []
        for i in range(0, len(texts), batch):
            enc = self.tok.encode_batch(texts[i:i + batch])
            ids = np.array([e.ids for e in enc], dtype=np.int64)
            mask = np.array([e.attention_mask for e in enc], dtype=np.int64)
            h = self.sess.run(None, {"input_ids": ids, "attention_mask": mask,
                                     "token_type_ids": np.zeros_like(ids)})[0]
            m = mask[..., None].astype(np.float32)
            v = (h * m).sum(1) / np.clip(m.sum(1), 1e-9, None)
            out.append(v / np.linalg.norm(v, axis=1, keepdims=True))
        return np.vstack(out) if out else np.zeros((0, 384), np.float32)

    def queries(self, texts: list[str]) -> np.ndarray:
        return self._embed([f"query: {t}" for t in texts])

    def passages(self, texts: list[str]) -> np.ndarray:
        return self._embed([f"passage: {t}" for t in texts])


@lru_cache(maxsize=1)
def embedder() -> Embedder:
    return Embedder()


class DenseIndex:
    """Cosine search over chunk embeddings, computed once per corpus."""

    def __init__(self, chunks, emb: Embedder | None = None):
        self.chunks = chunks
        self.emb = emb or embedder()
        self.M = self.emb.passages([c.text for c in chunks])

    def ranks(self, query: str) -> dict[str, int]:
        with np.errstate(all="ignore"):   # macOS Accelerate emits spurious matmul warnings on float32
            s = self.M @ self.emb.queries([query])[0]
        return {self.chunks[i].id: r for r, i in enumerate(np.argsort(-s), 1)}


if __name__ == "__main__":
    print("downloaded + verified:", download())

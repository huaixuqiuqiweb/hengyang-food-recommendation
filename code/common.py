# -*- coding: utf-8 -*-
"""
衡阳美食推荐流程 - 通用基础模块
================================
1) LocalEmbedder : 本地向量嵌入（可插拔、可复现）
2) LocalLLM      : 本地开源大模型客户端（Ollama / Qwen3.5 9B，可插拔）
3) 通用 IO / 可复现性工具

设计原则
--------
* 全部本地运行，不向任何第三方 API 发送门店数据。
* 固定随机种子，嵌入模型可持久化，保证流程可复现。
* 大模型不可用时降级路径显式记录（backend 字段），不伪造模型输出。

环境事实（2026-12-29 实测）
---------------------------
* Ollama 0.40.26，模型 qwen3.5:9b（Q4_K_M，capabilities: completion/vision/tools/thinking）
* /api/embed 返回 "This server does not support embeddings"，serve 亦不支持 --embeddings 标志
  => 向量嵌入默认使用本地 TF-IDF(char_wb 2-4gram) + TruncatedSVD + L2 归一化，
     属开源可复现的稠密向量表示；若将来部署嵌入模型，把 method 切到 "ollama" 即可。
"""
from __future__ import annotations

import json
import os
import pickle
import re
import time
import urllib.request
import urllib.error
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize

SEED = 42
OLLAMA_BASE = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")
DEFAULT_LLM_MODEL = os.environ.get("LOCAL_LLM_MODEL", "qwen3.5:9b")

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
CONFIG = ROOT / "code" / "config"
OUTPUT = ROOT / "output"
REPORTS = ROOT / "reports"

for _d in (DATA_RAW, DATA_PROCESSED, CONFIG, OUTPUT, REPORTS):
    _d.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------------------------------- #
# IO / 可复现性
# --------------------------------------------------------------------------- #
def set_seed(seed: int = SEED) -> None:
    np.random.seed(seed)


def load_json(path: str | Path, default=None):
    p = Path(path)
    if not p.exists():
        return default
    with p.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_json(obj, path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
    return p


def now_str() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())


def clean_text(s: str | None) -> str:
    """轻度文本清洗：去空白、去 Markdown 链接壳、去控制字符。"""
    if not s:
        return ""
    s = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", str(s))
    s = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


# --------------------------------------------------------------------------- #
# 本地向量嵌入
# --------------------------------------------------------------------------- #
class LocalEmbedder:
    """可插拔本地向量嵌入。

    method:
      tfidf_svd            : 中文 char_wb 2-4gram TF-IDF -> TruncatedSVD -> L2（默认，零下载）
      ollama               : Ollama /api/embed（需本地部署嵌入模型）
      sentence_transformers: 本地 sentence-transformers 模型（需已安装并缓存权重）
    """

    def __init__(self, method: str = "tfidf_svd", dim: int = 64,
                 seed: int = SEED, model: str | None = None):
        self.method = method
        self.dim = dim
        self.seed = seed
        self.model = model or DEFAULT_LLM_MODEL
        self.vectorizer = None
        self.svd = None
        self._fitted = False
        self._backend = method
        set_seed(seed)

    @property
    def backend(self) -> str:
        return self._backend

    def fit(self, texts: Sequence[str]) -> "LocalEmbedder":
        if self.method == "tfidf_svd":
            self.vectorizer = TfidfVectorizer(
                analyzer="char_wb", ngram_range=(2, 4), min_df=1,
                sublinear_tf=True, lowercase=True,
            )
            x = self.vectorizer.fit_transform([clean_text(t) for t in texts])
            d = min(self.dim, x.shape[1] - 1, x.shape[0] - 1)
            d = max(d, 2)
            self.svd = TruncatedSVD(n_components=d, random_state=self.seed)
            self.svd.fit(x)
            self._backend = f"tfidf_svd(char_wb2-4, dim={d}, seed={self.seed})"
        self._fitted = True
        return self

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        texts = [clean_text(t) for t in texts]
        if self.method == "tfidf_svd":
            if not self._fitted:
                self.fit(texts)
            x = self.vectorizer.transform(texts)
            v = normalize(self.svd.transform(x)).astype(np.float32)
            return v
        if self.method == "ollama":
            out = []
            for t in texts:
                r = _post_json(f"{OLLAMA_BASE}/api/embed",
                               {"model": self.model, "input": t}, timeout=90)
                emb = r.get("embeddings", [None])[0]
                if emb is None:
                    raise RuntimeError("Ollama /api/embed 未返回嵌入向量：" + str(r)[:200])
                out.append(emb)
            self._backend = f"ollama_embed({self.model})"
            return normalize(np.asarray(out, dtype=np.float32))
        if self.method == "sentence_transformers":
            from sentence_transformers import SentenceTransformer  # 可选依赖
            m = SentenceTransformer(self.model)
            self._backend = f"sentence_transformers({self.model})"
            return normalize(np.asarray(m.encode(texts), dtype=np.float32))
        raise ValueError(f"未知嵌入方法: {self.method}")

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("wb") as f:
            pickle.dump(self, f)
        return p

    @staticmethod
    def load(path: str | Path) -> "LocalEmbedder":
        with Path(path).open("rb") as f:
            return pickle.load(f)


def cosine_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """行向量组 a 与 b 的余弦相似度矩阵（输入需已 L2 归一化）。"""
    a = normalize(np.asarray(a, dtype=np.float32))
    b = normalize(np.asarray(b, dtype=np.float32))
    return a @ b.T


# --------------------------------------------------------------------------- #
# 本地开源大模型
# --------------------------------------------------------------------------- #
def _post_json(url: str, payload: dict, timeout: int = 180) -> dict:
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(url, data=data,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


class LocalLLM:
    """Ollama 本地开源大模型客户端（默认 qwen3.5:9b）。

    只使用 /api/chat（completion），关闭 thinking 以提速并稳定输出结构。
    调用方应先检查 available()，不可用时走显式降级，不伪造模型结论。
    """

    def __init__(self, model: str = DEFAULT_LLM_MODEL, base_url: str = OLLAMA_BASE,
                 timeout: int = 240, enabled: bool = True):
        self.model = model
        self.base_url = base_url
        self.timeout = timeout
        self.enabled = enabled
        self.calls = 0
        self.total_seconds = 0.0

    @property
    def backend(self) -> str:
        return f"ollama/{self.model} @ {self.base_url}" if self.available() else "unavailable"

    def available(self) -> bool:
        if not self.enabled:
            return False
        try:
            with urllib.request.urlopen(f"{self.base_url}/api/tags", timeout=3) as r:
                tags = json.loads(r.read().decode("utf-8"))
            names = [m["name"] for m in tags.get("models", [])]
            return any(self.model in n or n in self.model for n in names)
        except Exception:
            return False

    def chat(self, prompt: str, system: str | None = None,
             num_predict: int = 512, think: bool = False,
             temperature: float = 0.2) -> str | None:
        if not self.available():
            return None
        msgs = []
        if system:
            msgs.append({"role": "system", "content": system})
        msgs.append({"role": "user", "content": prompt})
        t0 = time.time()
        try:
            r = _post_json(f"{self.base_url}/api/chat", {
                "model": self.model, "messages": msgs, "stream": False,
                "think": think,
                "options": {"num_predict": num_predict, "temperature": temperature},
            }, timeout=self.timeout)
            self.calls += 1
            self.total_seconds += time.time() - t0
            return r.get("message", {}).get("content", "").strip()
        except (urllib.error.URLError, TimeoutError, Exception) as e:  # noqa: B014
            self.total_seconds += time.time() - t0
            print(f"[LocalLLM] 调用失败，降级：{type(e).__name__}: {str(e)[:160]}")
            return None

    @staticmethod
    def extract_json(text: str | None):
        """从模型文本里稳健提取第一个 JSON 对象/数组。"""
        if not text:
            return None
        t = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
        for start, end in (("{", "}"), ("[", "]")):
            i, j = t.find(start), t.rfind(end)
            if i >= 0 and j > i:
                try:
                    return json.loads(t[i:j + 1])
                except json.JSONDecodeError:
                    pass
        return None


def llm_rerank(llm: LocalLLM, profile_text: str, rules: dict,
               candidates: list[dict], batch_size: int = 6) -> dict:
    """用本地大模型对候选做语义重排打分（0-10）并给一句理由。

    返回 {"scores": {shop_id: {"score": float, "reason": str}}, "backend": str,
          "calls": int, "seconds": float, "status": "ok"|"unavailable"|"failed"}
    """
    result = {"scores": {}, "backend": llm.backend, "calls": 0,
              "seconds": 0.0, "status": "unavailable"}
    if not llm.available():
        return result
    t0 = time.time()
    ok = 0
    for s in range(0, len(candidates), batch_size):
        batch = candidates[s:s + batch_size]
        lines = []
        for c in batch:
            lines.append(
                f"- {c['id']} | {c['name']} | 人均{c.get('avg_price', '未知')}元 | "
                f"口味: {c.get('flavor', '')} | 风土: {c.get('background', '')} | "
                f"品类: {c.get('category', '')}"
            )
        prompt = (
            "你是湖南衡阳本地美食顾问。请依据食客偏好与评分规则，为下列每家店打一个 0-10 的\n"
            "「口味契合度」分数（10 为最契合），并给出一句不超过 30 字的中文理由。\n\n"
            f"【食客口味偏好】{profile_text}\n"
            f"【评分规则要点】{json.dumps(rules, ensure_ascii=False)[:600]}\n\n"
            "【候选门店】\n" + "\n".join(lines) + "\n\n"
            "严格只输出 JSON 数组，不要解释、不要 Markdown 代码块：\n"
            '[{"id":"...","score":8.5,"reason":"..."}, ...]'
        )
        txt = llm.chat(prompt, system="只输出严格 JSON，不输出多余文字。",
                       num_predict=64 * len(batch) + 120, think=False)
        arr = LocalLLM.extract_json(txt)
        if isinstance(arr, list):
            for it in arr:
                if isinstance(it, dict) and "id" in it:
                    try:
                        sc = float(it.get("score", 0))
                    except (TypeError, ValueError):
                        continue
                    # 模型产出原样落盘：不做润色、不截断、不二次加工
                    result["scores"][str(it["id"])] = {
                        "score": sc,
                        "reason": str(it.get("reason", "")),
                    }
                    ok += 1
        else:
            print(f"[llm_rerank] 批次 {s // batch_size + 1} 未解析出 JSON，原始输出: {str(txt)[:200]}")
    result["calls"] = llm.calls
    result["seconds"] = round(time.time() - t0, 2)
    result["status"] = "ok" if ok > 0 else "failed"
    return result

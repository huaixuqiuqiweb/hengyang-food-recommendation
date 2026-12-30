# -*- coding: utf-8 -*-
"""
个性化口味匹配与打分流程
========================
输入：
  data/processed/food_dataset.json   结构化美食数据集（data-extractor 产出）
  code/config/taste_profile.json     用户口味偏好（由用户提供，可替换）
  code/config/scoring_rules.json     用户评分规则（由用户提供，可替换）
输出：
  output/match_result.json / .csv / .md
  output/embedding_model.pkl         持久化嵌入模型（可复现）
  output/run_meta.json               本次运行环境与降级记录

用法：
  python code/match.py
  python code/match.py --profile my_profile.json --rules my_rules.json --topk 10
  python code/match.py --no-llm          # 强制降级，用于对照实验
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path

import numpy as np

from common import (CONFIG, DATA_PROCESSED, OUTPUT, ROOT, LocalEmbedder, LocalLLM,
                    clean_text, cosine_matrix, llm_rerank, load_json, now_str,
                    save_json, set_seed)

DEF_PROFILE = CONFIG / "taste_profile.json"
DEF_RULES = CONFIG / "scoring_rules.json"
DEF_DATA = DATA_PROCESSED / "food_dataset.json"


# --------------------------------------------------------------------------- #
def load_records(path: Path) -> list[dict]:
    obj = load_json(path, default={})
    if isinstance(obj, dict):
        recs = obj.get("records", obj.get("data", []))
    elif isinstance(obj, list):
        recs = obj
    else:
        raise ValueError("数据集格式无法识别")
    out = []
    for i, r in enumerate(recs):
        r = dict(r)
        r.setdefault("id", f"HY{i + 1:03d}")
        r["id"] = str(r["id"])
        r.setdefault("name", "未知门店")
        r.setdefault("flavor", "")
        r.setdefault("background", "")
        r.setdefault("taste_tags", [])
        r.setdefault("category", "")
        r.setdefault("price_basis", "")
        r.setdefault("specialty", "")
        r.setdefault("honors", [])
        r.setdefault("district", "")
        r.setdefault("address", "")
        r.setdefault("lat", None)
        r.setdefault("lng", None)
        out.append(r)
    return out


def shop_text(r: dict) -> str:
    parts = [r["name"], r.get("category", ""), r.get("specialty", ""),
             r.get("flavor", ""), " ".join(r.get("taste_tags", []) or []),
             r.get("background", ""), r.get("address", ""),
             " ".join(r.get("honors", []) or [])]
    return clean_text(" ".join(str(p) for p in parts if p))


def profile_text(p: dict) -> str:
    parts = [p.get("taste_text", ""), " ".join(p.get("liked_keywords", []) or []),
             " ".join([f"{k} {v}" for k, v in (p.get("flavor_weights") or {}).items()]),
             " ".join(p.get("preferred_categories", []) or [])]
    return clean_text(" ".join(str(x) for x in parts if x))


def to_float(v):
    if v is None or v == "":
        return None
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return float(v)
    s = str(v).replace("¥", "").replace("元", "").strip()
    m = __import__("re").search(r"\d+(?:\.\d+)?", s)
    return float(m.group()) if m else None


def value_score(price, budget: float, sweet: float) -> float:
    """性价比：预算内线性递减 + 甜点价高斯加成，输出 [0,1]。"""
    if price is None:
        return 0.45  # 价格缺失给中性偏低分，并单独标注
    budget = max(float(budget), 1.0)
    sweet = max(float(sweet), 1.0)
    linear = max(0.0, min(1.0, 1.0 - price / budget))
    gauss = math.exp(-0.5 * ((price - sweet) / max(sweet * 0.8, 1.0)) ** 2)
    return round(max(0.0, min(1.0, 0.6 * linear + 0.4 * gauss)), 4)


def rule_score(r: dict, p: dict) -> tuple[float, list[str]]:
    """规则命中分：正向关键词 / 风味权重 / 荣誉 / 区域 / 品类，负向关键词扣分。"""
    text = shop_text(r)
    hits, s = [], 0.0
    for kw in p.get("liked_keywords", []) or []:
        if kw and kw in text:
            s += 0.12
            hits.append(f"命中偏好:{kw}")
    for tag, w in (p.get("flavor_weights") or {}).items():
        if tag and (tag in text or tag in " ".join(r.get("taste_tags", []) or [])):
            s += 0.10 * float(w)
            hits.append(f"风味:{tag}")
    if r.get("honors"):
        s += 0.20
        hits.append("榜单荣誉")
    if p.get("preferred_districts") and r.get("district") in p["preferred_districts"]:
        s += 0.10
        hits.append("偏好区域")
    if p.get("preferred_categories") and r.get("category") in p["preferred_categories"]:
        s += 0.10
        hits.append("偏好品类")
    for kw in p.get("disliked_keywords", []) or []:
        if kw and kw in text:
            s -= 0.20
            hits.append(f"回避项:{kw}")
    return round(max(0.0, min(1.0, s)), 4), hits


def normalize_weights(w: dict, llm_ok: bool, fallback: float) -> dict:
    w = dict(w)
    if not llm_ok:
        w["llm_score"] = float(fallback)
    tot = sum(max(0.0, float(v)) for v in w.values())
    if tot <= 0:
        return {k: 1.0 / len(w) for k in w}
    return {k: max(0.0, float(v)) / tot for k, v in w.items()}


def hard_filter(recs: list[dict], p: dict, rules: dict) -> tuple[list[dict], list[dict]]:
    hf = rules.get("hard_filters", {}) or {}
    maxp = to_float(hf.get("max_avg_price")) or to_float(p.get("budget_max")) or 1e9
    excl = set(hf.get("exclude_tags") or []) | set(p.get("exclude_tags") or [])
    allow = set(hf.get("districts_allowlist") or [])
    kept, dropped = [], []
    for r in recs:
        price = to_float(r.get("avg_price"))
        tags = set(r.get("taste_tags") or []) | set(r.get("honors") or [])
        reason = None
        if price is not None and price > maxp:
            reason = f"人均 {price} 超出预算 {maxp}"
        elif excl & tags:
            reason = "命中排除标签"
        elif allow and r.get("district") not in allow:
            reason = "不在区域白名单"
        (dropped if reason else kept).append(dict(r, _drop_reason=reason) if reason else r)
    return kept, dropped


# --------------------------------------------------------------------------- #
def run(profile_path: Path, rules_path: Path, data_path: Path,
        topk: int | None = None, no_llm: bool = False,
        embed_method: str | None = None, write_output: bool = True) -> dict:
    t0 = time.time()
    p = load_json(profile_path, default={}) or {}
    rules = load_json(rules_path, default={}) or {}
    recs = load_records(data_path)
    if not recs:
        raise RuntimeError(f"数据集为空：{data_path}")
    set_seed(int((rules.get("embed") or {}).get("seed", 42)))

    kept, dropped = hard_filter(recs, p, rules)
    texts = [shop_text(r) for r in kept]
    ptxt = profile_text(p)
    ecfg = rules.get("embed") or {}
    method = embed_method or ecfg.get("method", "tfidf_svd")
    emb = LocalEmbedder(method=method, dim=int(ecfg.get("dim", 64)),
                        seed=int(ecfg.get("seed", 42)))
    emb.fit([ptxt] + texts)
    pv = emb.encode([ptxt])
    sv = emb.encode(texts)
    raw_sims = cosine_matrix(sv, pv).reshape(-1)
    # 原始余弦在 char_ngram+SVD 空间里绝对值偏低，做候选集内 min-max 归一化
    # 以提升区分度；原始值保留在 taste_sim_raw 供报告核验。
    lo, hi = float(raw_sims.min()), float(raw_sims.max())
    sims = ((raw_sims - lo) / (hi - lo)) if hi > lo + 1e-9 else np.full_like(raw_sims, 0.5)

    lcfg = rules.get("llm") or {}
    llm = LocalLLM(model=lcfg.get("model", "qwen3.5:9b"),
                   base_url=lcfg.get("base_url", "http://127.0.0.1:11434"),
                   enabled=(not no_llm) and bool(lcfg.get("enabled", True)))
    topn = int(rules.get("rerank_pool", 20))
    order = np.argsort(-sims)[:topn]
    pool = [{"id": kept[i]["id"], "name": kept[i]["name"],
             "avg_price": kept[i].get("avg_price"), "flavor": kept[i].get("flavor", ""),
             "background": kept[i].get("background", ""),
             "category": kept[i].get("category", "")} for i in order]
    rr = llm_rerank(llm, ptxt, rules, pool)
    llm_ok = rr["status"] == "ok"
    llm_scores = rr["scores"]

    w = normalize_weights(rules.get("weights", {}), llm_ok,
                          float(rules.get("llm_weight_if_unavailable", 0.0)))
    th = rules.get("thresholds", {}) or {}
    budget = to_float(p.get("budget_max")) or 60.0
    sweet = to_float(p.get("price_sweet_spot")) or 18.0

    scored = []
    for i, r in enumerate(kept):
        price = to_float(r.get("avg_price"))
        s_taste = float(np.clip(sims[i], 0.0, 1.0))
        s_value = value_score(price, budget, sweet)
        s_rule, hits = rule_score(r, p)
        lj = llm_scores.get(r["id"])
        s_llm = (lj["score"] / 10.0) if lj else 0.0
        total = 100.0 * (w.get("taste_sim", 0) * s_taste +
                         w.get("value_score", 0) * s_value +
                         w.get("rule_score", 0) * s_rule +
                         w.get("llm_score", 0) * s_llm)
        high_value = s_value >= float(th.get("high_value_label", 0.55))
        high_taste = s_taste >= float(th.get("high_taste_label", 0.35))
        reason = (lj["reason"] if lj and lj.get("reason") else
                  ("；".join(hits[:3]) or f"口味相似度 {s_taste:.2f}，性价比 {s_value:.2f}"))
        scored.append({
            "rank": 0, "id": r["id"], "name": r["name"],
            "district": r.get("district", ""), "address": r.get("address", ""),
            "category": r.get("category", ""), "avg_price": price,
            "price_basis": r.get("price_basis", ""),
            "price_is_unit": str(r.get("price_basis", "")).startswith("单品"),
            "flavor": r.get("flavor", ""), "background": r.get("background", ""),
            "honors": r.get("honors", []), "lat": r.get("lat"), "lng": r.get("lng"),
            "taste_sim": round(s_taste, 4), "taste_sim_raw": round(float(raw_sims[i]), 4),
            "value_score": s_value,
            "rule_score": s_rule, "llm_score": round(s_llm, 4),
            "llm_reason": lj["reason"] if lj else None,
            "total_score": round(total, 2),
            "high_value": high_value, "high_taste": high_taste,
            "recommended": bool(high_value and high_taste and
                                s_taste >= float(th.get("min_taste_sim", 0.10)) and
                                s_value >= float(th.get("min_value_score", 0.30))),
            "rule_hits": hits, "reason": reason,
            "source_urls": r.get("source_urls", []),
        })
    scored.sort(key=lambda x: -x["total_score"])
    for k, s in enumerate(scored):
        s["rank"] = k + 1
    k = topk or int(rules.get("topk", 12))
    top = scored[:k]

    meta = {
        "run_time": now_str(), "profile": str(profile_path), "rules": str(rules_path),
        "dataset": str(data_path), "seed": int(ecfg.get("seed", 42)),
        "embed_backend": emb.backend, "llm_backend": rr["backend"],
        "taste_sim_normalization": "minmax_over_candidates (raw cosine kept in taste_sim_raw)",
        "llm_status": rr["status"], "llm_calls": rr["calls"], "llm_seconds": rr["seconds"],
        "weights_normalized": w, "total_records": len(recs),
        "kept_after_hard_filter": len(kept), "dropped": len(dropped),
        "drop_reasons": [{"name": d["name"], "reason": d["_drop_reason"]} for d in dropped],
        "unit_price_records": sum(1 for s in scored if s["price_is_unit"]),
        "priced_records": sum(1 for s in scored if s["avg_price"] is not None),
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    # 对照实验会多组复用本函数；write_output=False 时只返回结果，不覆盖主交付物。
    if write_output:
        emb.save(OUTPUT / "embedding_model.pkl")
        save_json({"meta": meta, "results": scored, "top": top}, OUTPUT / "match_result.json")
        save_json(meta, OUTPUT / "run_meta.json")

        with (OUTPUT / "match_result.csv").open("w", encoding="utf-8-sig", newline="") as f:
            cols = ["rank", "id", "name", "district", "address", "category", "avg_price",
                    "taste_sim", "value_score", "rule_score", "llm_score", "total_score",
                    "recommended", "flavor", "reason"]
            wcsv = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
            wcsv.writeheader()
            for s in scored:
                wcsv.writerow(s)

        lines = ["# 衡阳美食个性化匹配打分结果", "",
                 f"- 运行时间：{meta['run_time']}",
                 f"- 偏好方案：`{p.get('profile_name', profile_path.name)}`",
                 f"- 评分规则：`{rules.get('rule_name', rules_path.name)}`",
                 f"- 嵌入通道：`{emb.backend}`；大模型通道：`{rr['backend']}`（{rr['status']}）",
                 f"- 归一化权重：{json.dumps(w, ensure_ascii=False)}",
                 f"- 硬过滤后候选 {len(kept)} 家（剔除 {len(dropped)} 家），取 Top {len(top)}",
                 f"- 价格口径：{meta['priced_records']} 家有价格、{len(kept) - meta['priced_records']} 家缺失（性价比取中性 0.45）；"
                 f"其中 {meta['unit_price_records']} 家为「单品一碗价」而非人均，已逐条透出在 price_basis 字段，"
                 "其性价比分可能偏高，属公开来源口径限制，未对数据集做任何换算或改写",
                 "", "| 排名 | 门店 | 区域 | 人均 | 口味相似 | 性价比 | 规则 | 大模型 | 总分 | 推荐 |",
                 "|---:|---|---|---:|---:|---:|---:|---:|---:|:---:|"]
        for s in top:
            lines.append(f"| {s['rank']} | {s['name']} | {s['district']} | "
                         f"{s['avg_price'] if s['avg_price'] is not None else '未知'} | "
                         f"{s['taste_sim']:.3f} | {s['value_score']:.3f} | {s['rule_score']:.3f} | "
                         f"{s['llm_score']:.3f} | **{s['total_score']:.2f}** | "
                         f"{'是' if s['recommended'] else '否'} |")
        lines += ["", "## 推荐理由（Top 榜单）", ""]
        for s in top:
            lines.append(f"- **{s['rank']}. {s['name']}**（{s['total_score']:.2f} 分）：{s['reason']}")
        (OUTPUT / "match_result.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"meta": meta, "results": scored, "top": top}


def main():
    ap = argparse.ArgumentParser(description="衡阳美食个性化口味匹配与打分")
    ap.add_argument("--profile", default=str(DEF_PROFILE))
    ap.add_argument("--rules", default=str(DEF_RULES))
    ap.add_argument("--data", default=str(DEF_DATA))
    ap.add_argument("--topk", type=int, default=None)
    ap.add_argument("--no-llm", action="store_true", help="禁用本地大模型（对照实验用）")
    ap.add_argument("--embed-method", default=None)
    a = ap.parse_args()
    out = run(Path(a.profile), Path(a.rules), Path(a.data), a.topk, a.no_llm,
              a.embed_method)
    m = out["meta"]
    print(f"[match] 完成：候选 {m['kept_after_hard_filter']} 家，"
          f"嵌入={m['embed_backend']}，LLM={m['llm_status']}，耗时 {m['elapsed_seconds']}s")
    for s in out["top"][:10]:
        print(f"  {s['rank']:>2}. {s['name']:<18} {s['total_score']:>6.2f}  "
              f"口味{s['taste_sim']:.2f} 性价比{s['value_score']:.2f}")


if __name__ == "__main__":
    main()

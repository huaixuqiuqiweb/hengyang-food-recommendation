# -*- coding: utf-8 -*-
"""
个性化店铺口味匹配与打分流程（本轮主交付）
==========================================
既定前提：会调用本地已部署开源大模型（Ollama / qwen3.5:9b），设计与说明一律不按
「不调用本地大模型」理解。模型分析数据（原始分数、原始理由、字段、措辞、顺序、格式）
严格原样落盘与呈现；不改写、不润色、不优化、不美化、不补全、不重新组织。

输入（均可通过命令行替换为「我提供的」文件）：
  --profile  code/config/taste_profile.json     口味偏好
  --rules    code/config/scoring_rules.json     评分规则（权重 / 筛选阈值 / 硬过滤 / 嵌入 / 模型）
  --data     data/processed/food_dataset.json   待筛选店铺资料

输出：
  output/taste_match_result.json    全量候选 + Top 榜单（含 7 项必含字段与可解释字段）
  output/taste_match_result.csv     扁平表，便于 Excel 核对
  output/taste_match_result.md      人读报告：榜单、关键匹配理由、主要扣分点、规则依据、模型原始输出（原样）
  output/taste_match_meta.json      运行环境、生效配置、复现命令
  output/taste_match_embedding.pkl  持久化嵌入模型（可复现）

用法：
  python code/taste_match.py
  python code/taste_match.py --rules my_rules.json --profile my_profile.json --topk 10
  python code/taste_match.py --no-llm        # 仅用于对照，不是既定前提

流程：
  硬过滤 -> 向量嵌入口味语义匹配 -> 本地大模型语义重排 -> 四分项打分 -> 归一化权重加权总分
  -> 筛选阈值真正参与筛选 -> 按总分排序输出 -> 生成可解释字段（理由/扣分点/规则依据）
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np

from common import (CONFIG, DATA_PROCESSED, OUTPUT, REPORTS, LocalEmbedder, LocalLLM,
                    cosine_matrix, llm_rerank, load_json, now_str, save_json, set_seed)
from match import (hard_filter, load_records, normalize_weights, profile_text,
                   rule_score, shop_text, to_float, value_score)

DEF_PROFILE = CONFIG / "taste_profile.json"
DEF_RULES = CONFIG / "scoring_rules.json"
DEF_DATA = DATA_PROCESSED / "food_dataset.json"

SUB_ITEMS = [
    ("taste_sim", "口味匹配分", "weights.taste_sim"),
    ("value_score", "性价比分", "weights.value_score"),
    ("rule_score", "规则命中分", "weights.rule_score"),
    ("llm_score", "本地大模型重排分", "weights.llm_score"),
]


# --------------------------------------------------------------------------- #
# 可解释字段：关键匹配理由 / 主要扣分点 / 对应评分规则依据
# --------------------------------------------------------------------------- #
def key_match_reasons(s: dict, lj: dict | None, w: dict) -> list[dict]:
    """关键匹配理由：正向加权贡献 + 规则命中 + 本地大模型原始理由（原样）。"""
    out: list[dict] = []
    contrib = []
    for key, cname, wpath in SUB_ITEMS:
        c = float(w.get(key, 0)) * float(s[key]) * 100.0
        if c > 0:
            contrib.append((c, key, cname, wpath))
    for c, key, cname, wpath in sorted(contrib, reverse=True)[:3]:
        out.append({
            "type": "分项正向贡献",
            "text": f"{cname} {s[key]:.4f}，按 {wpath}={w.get(key, 0):.4f} 计入总分，贡献 {c:.2f} 分",
        })
    for h in s["rule_hits"][:5]:
        if not h.startswith("回避项:"):
            out.append({"type": "评分规则命中", "text": h})
    # 关键匹配理由一律由确定性模板生成，不取用、不拼接、不改写 llm_reason；
    # 模型原始理由只在 llm_reason / reason 与报告独立小节中原样呈现。
    if not out:
        out.append({"type": "分项正向贡献", "text": f"口味相似度 {s['taste_sim']:.4f}，性价比 {s['value_score']:.4f}"})
    return out


def key_deductions(s: dict, r: dict, p: dict, rules: dict, w: dict,
                   lj: dict | None, th: dict) -> list[dict]:
    """主要扣分点：可量化的分项加权损失 + 离散事件型扣分，全部可追溯到规则键路径。"""
    out: list[dict] = []

    # 1) 分项相对理论满分的加权损失 = 归一化权重 × (1 - 分项得分) × 100
    for key, cname, wpath in SUB_ITEMS:
        loss = float(w.get(key, 0)) * (1.0 - float(s[key])) * 100.0
        if loss <= 1e-6:
            continue
        out.append({
            "type": "分项加权损失",
            "item": cname,
            "weight_path": wpath,
            "weight": round(float(w.get(key, 0)), 4),
            "sub_score": s[key],
            "loss": round(loss, 2),
            "text": f"{cname} {s[key]:.4f}（{wpath}={w.get(key, 0):.4f}），相对满分损失 {loss:.2f} 分",
        })
    out.sort(key=lambda x: -x.get("loss", 0))

    # 2) 离散事件型扣分（可复现、可追溯）
    text = shop_text(r)
    for kw in p.get("disliked_keywords", []) or []:
        if kw and kw in text:
            out.append({"type": "回避项命中", "rule_path": "taste_profile.disliked_keywords",
                        "text": f"命中回避项「{kw}」，按规则每条扣 0.20 规则分"})
    if s["avg_price"] is None:
        out.append({"type": "价格缺口", "rule_path": "thresholds.min_value_score",
                    "text": "无公开人均价格，未猜值；性价比分按 value_score() 中性值 0.45 处理"})
    if s["price_is_unit"]:
        out.append({"type": "价格口径限制", "rule_path": "weights.value_score",
                    "text": f"价格口径为「{s['price_basis'][:40]}」即单品一碗价而非人均，性价比分可能偏高，属公开来源口径限制，未换算"})
    if p.get("preferred_districts") and r.get("district") not in p["preferred_districts"]:
        out.append({"type": "区域未命中", "rule_path": "taste_profile.preferred_districts",
                    "text": f"区域「{r.get('district') or '未标注'}」不在偏好区域，规则分缺 0.10 区域加成"})
    if p.get("preferred_categories") and r.get("category") not in p["preferred_categories"]:
        out.append({"type": "品类未命中", "rule_path": "taste_profile.preferred_categories",
                    "text": f"品类「{r.get('category') or '未标注'}」不在偏好品类，规则分缺 0.10 品类加成"})
    if not r.get("honors"):
        out.append({"type": "荣誉缺口", "rule_path": "weights.rule_score",
                    "text": "无 honors 榜单/荣誉记录，规则分缺 0.20 加成"})
    if lj is None and float(w.get("llm_score", 0)) > 0:
        out.append({"type": "模型重排未覆盖", "rule_path": "rerank_pool",
                    "text": f"未进入 rerank_pool Top-{int(rules.get('rerank_pool', 20))}，无本地大模型重排分，llm_score 记 0"})
    for label, key, path in (("口味匹配分", "taste_sim", "thresholds.min_taste_sim"),
                             ("性价比分", "value_score", "thresholds.min_value_score")):
        gate = float(th.get(key, 0))
        if float(s[key]) < gate:
            out.append({"type": "筛选阈值未达标", "rule_path": path,
                        "text": f"{label} {s[key]:.4f} < {path}={gate}，未通过筛选阈值"})
    return out


def rule_basis(s: dict, rules: dict, w: dict, th: dict, p: dict,
               emb_backend: str, rr: dict, formula: str) -> list[dict]:
    """对应评分规则依据：逐条列出生效的键路径、取值与对本店的作用。"""
    out: list[dict] = []
    for key, cname, wpath in SUB_ITEMS:
        out.append({"path": wpath, "value": round(float(w.get(key, 0)), 4),
                    "effect": f"{cname} {s[key]:.4f} × 归一化权重 {w.get(key, 0):.4f} × 100"})
    tmap = {"min_taste_sim": "taste_sim", "min_value_score": "value_score"}
    for k, v in th.items():
        key = tmap.get(k)
        effect = (f"{key} {s[key]:.4f} VS {k}={v}，"
                  f"{'达标' if (key is None or float(s[key]) >= float(v)) else '未达标'}") if key else f"标签/附加阈值 {k}={v}"
        out.append({"path": f"thresholds.{k}", "value": v, "effect": effect})
    hf = rules.get("hard_filters", {}) or {}
    for k, v in hf.items():
        out.append({"path": f"hard_filters.{k}", "value": v,
                    "effect": "硬过滤条件，本店已通过" if v else "未启用"})
    out.append({"path": "embed.method / embed.dim / embed.seed",
                "value": f"{rules.get('embed', {}).get('method')} / {rules.get('embed', {}).get('dim')} / {rules.get('embed', {}).get('seed')}",
                "effect": f"实际嵌入后端 {emb_backend}"})
    lcfg = rules.get("llm", {}) or {}
    out.append({"path": "llm.enabled / llm.model / llm.base_url",
                "value": f"{lcfg.get('enabled')} / {lcfg.get('model')} / {lcfg.get('base_url')}",
                "effect": f"本地大模型通道 {rr['backend']}（{rr['status']}），模型产出原样落盘"})
    out.append({"path": "rerank_pool / topk",
                "value": f"{rules.get('rerank_pool')} / {rules.get('topk')}",
                "effect": "重排候选池大小 / 榜单长度"})
    out.append({"path": "taste_profile.budget_max / price_sweet_spot",
                "value": f"{p.get('budget_max')} / {p.get('price_sweet_spot')}",
                "effect": "value_score() 的预算上限与甜点价参数"})
    out.append({"path": "taste_profile.require_high_value / require_high_taste",
                "value": f"{bool(p.get('require_high_value'))} / {bool(p.get('require_high_taste'))}",
                "effect": "为真时把 high_value_label / high_taste_label 升级为筛选门槛；"
                          "上方 thresholds 已列出生效后的值"})
    out.append({"path": "total_score 计算式", "value": formula,
                "effect": "总分 = 100 × Σ(归一化权重 × 分项得分)"})
    return out


def total_formula(s: dict, w: dict) -> str:
    parts = [f"{w.get(k, 0):.4f}×{s[k]:.4f}" for k, _, _ in SUB_ITEMS]
    return f"100 × ({' + '.join(parts)}) = {s['total_score']:.2f}"


# --------------------------------------------------------------------------- #
def run(profile_path: Path, rules_path: Path, data_path: Path,
        topk: int | None = None, no_llm: bool = False,
        embed_method: str | None = None, write_output: bool = True,
        rerank_result: dict | None = None) -> dict:
    t0 = time.time()
    p = load_json(profile_path, default={}) or {}
    rules = load_json(rules_path, default={}) or {}
    recs = load_records(data_path)
    if not recs:
        raise RuntimeError(f"数据集为空：{data_path}")
    ecfg = rules.get("embed") or {}
    seed = int(ecfg.get("seed", 42))
    set_seed(seed)

    # 1) 硬过滤
    kept, dropped = hard_filter(recs, p, rules)

    # 2) 向量嵌入 + 口味语义匹配（既定前提：调用本地大模型；嵌入层为本地固定种子稠密向量）
    texts = [shop_text(r) for r in kept]
    ptxt = profile_text(p)
    method = embed_method or ecfg.get("method", "tfidf_svd")
    emb = LocalEmbedder(method=method, dim=int(ecfg.get("dim", 64)), seed=seed)
    emb.fit([ptxt] + texts)
    pv, sv = emb.encode([ptxt]), emb.encode(texts)
    raw_sims = cosine_matrix(sv, pv).reshape(-1)
    # 候选集内 min-max 归一化属打分算法层，不改动模型文件与模型输出；原始余弦保留
    lo, hi = float(raw_sims.min()), float(raw_sims.max())
    sims = ((raw_sims - lo) / (hi - lo)) if hi > lo + 1e-9 else np.full_like(raw_sims, 0.5)

    # 3) 本地大模型语义重排（既定前提：会调用；不可用时显式降级，不伪造模型输出）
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
    # 既定前提：会调用本地大模型。rerank_result 供敏感性验证复用同一份「模型原始输出」，
    # 复用时不做任何改写/重排/重新组织，保证各对照组只变化权重与阈值。
    rr = rerank_result if rerank_result is not None else llm_rerank(llm, ptxt, rules, pool)
    llm_scores = rr["scores"]

    # 4) 权重归一化 / 阈值 / 价格参数
    w = normalize_weights(rules.get("weights", {}), rr["status"] == "ok",
                          float(rules.get("llm_weight_if_unavailable", 0.0)))
    th = dict(rules.get("thresholds", {}) or {})
    budget = to_float(p.get("budget_max")) or 60.0
    sweet = to_float(p.get("price_sweet_spot")) or 18.0
    k = topk or int(rules.get("topk", 12))

    # 5) 用户偏好中的硬约束升级为筛选门槛（按用户提供的规则调整，可追溯）
    extra_gates: dict[str, float] = {}
    if p.get("require_high_value"):
        extra_gates["min_value_score"] = float(th.get("high_value_label", 0.55))
    if p.get("require_high_taste"):
        extra_gates["min_taste_sim"] = float(th.get("high_taste_label", 0.35))
    th_eff = dict(th)
    for g, v in extra_gates.items():
        th_eff[g] = max(float(th.get(g, 0)), v)

    # 6) 四分项打分 + 可解释字段
    results: list[dict] = []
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
        # 筛选阈值真正参与筛选
        gates = {"min_taste_sim": s_taste, "min_value_score": s_value}
        failed_gates = [g for g, v in gates.items() if v < float(th_eff.get(g, 0))]
        if "min_total_score" in th and total < float(th["min_total_score"]):
            failed_gates.append("min_total_score")
        if "min_rule_score" in th and s_rule < float(th["min_rule_score"]):
            failed_gates.append("min_rule_score")
        qualified = not failed_gates
        high_value = s_value >= float(th.get("high_value_label", 0.55))
        high_taste = s_taste >= float(th.get("high_taste_label", 0.35))

        s = {
            "rank": 0, "id": r["id"],
            "name": r["name"],                                  # 店铺名称
            "district": r.get("district", ""), "address": r.get("address", ""),
            "category": r.get("category", ""), "avg_price": price,
            "price_basis": r.get("price_basis", ""),
            "price_is_unit": str(r.get("price_basis", "")).startswith("单品"),
            "flavor": r.get("flavor", ""), "background": r.get("background", ""),
            "honors": r.get("honors", []), "lat": r.get("lat"), "lng": r.get("lng"),
            "taste_sim": round(s_taste, 4),                     # 口味匹配分
            "taste_match_score": round(s_taste * 100, 2),      # 口味匹配分（百分制镜像，纯线性换算）
            "taste_sim_raw": round(float(raw_sims[i]), 4),
            "value_score": s_value,                             # 性价比分
            "value_match_score": round(s_value * 100, 2),      # 性价比分（百分制镜像，纯线性换算）
            "rule_score": s_rule,
            "llm_score": round(s_llm, 4),
            "llm_score_raw": (lj["score"] if lj else None),     # 模型原始数值（0-10），原样保留
            "llm_reason": (lj["reason"] if lj else None),       # 模型原始措辞，原样保留
            "total_score": round(total, 2),                     # 总分
            "deduction_total": round(100.0 - total, 2),        # 加权损失合计，恒等于 Σ 分项加权损失
            "high_value": high_value, "high_taste": high_taste,
            "qualified": qualified, "failed_gates": failed_gates,
            "filter_reasons": [
                f"未达 thresholds.{g}={th_eff.get(g)}（实测 {gates[g]:.4f}），qualified=false"
                for g in failed_gates],
            "recommended": bool(qualified and high_value and high_taste),
            "rule_hits": hits,
            "reason": (lj["reason"] if lj and lj.get("reason") else
                       ("；".join(hits[:3]) or f"口味相似度 {s_taste:.2f}，性价比 {s_value:.2f}")),
            "source_urls": r.get("source_urls", []),
        }
        s["key_match_reasons"] = key_match_reasons(s, lj, w)                 # 关键匹配理由
        s["key_deductions"] = key_deductions(s, r, p, rules, w, lj, th_eff)   # 主要扣分点
        s["rule_basis"] = rule_basis(s, rules, w, th_eff, p, emb.backend, rr,
                                     total_formula(s, w))                     # 对应评分规则依据
        results.append(s)

    results.sort(key=lambda x: -x["total_score"])
    for idx, s in enumerate(results):
        s["rank"] = idx + 1
    # 自动筛选：榜单只从通过阈值的店铺中按总分排序产生
    qualified_list = [s for s in results if s["qualified"]]
    top = qualified_list[:k]
    threshold_relaxed = len(top) < k

    meta = {
        "run_time": now_str(),
        "profile": str(profile_path), "rules": str(rules_path), "dataset": str(data_path),
        "seed": seed, "embed_backend": emb.backend,
        "llm_backend": rr["backend"], "llm_status": rr["status"],
        "llm_calls": rr["calls"], "llm_seconds": rr["seconds"],
        "llm_assumption": "既定前提：会调用本地大模型；模型产出原样落盘，不改写/不润色/不优化/不美化/不补全/不重新组织",
        "taste_sim_normalization": "minmax_over_candidates（打分算法层；原始余弦保留在 taste_sim_raw；不改动模型文件与模型输出）",
        "weights_normalized": w,
        "thresholds_effective": th_eff,
        "thresholds_raw": th,
        "extra_gates_from_profile": extra_gates,
        "hard_filters_effective": rules.get("hard_filters", {}),
        "budget_max": p.get("budget_max"), "price_sweet_spot": p.get("price_sweet_spot"),
        "rerank_pool": topn, "topk": k,
        "total_records": len(recs), "kept_after_hard_filter": len(kept), "dropped": len(dropped),
        "drop_reasons": [{"name": d["name"], "reason": d["_drop_reason"]} for d in dropped],
        "qualified_count": len(qualified_list), "top_count": len(top),
        "threshold_relaxed": threshold_relaxed,
        "threshold_mode": "soft",  # 未达标记录仍留在 results，但不进入 top
        "threshold_shortfall": max(0, k - len(qualified_list)),
        "self_check": {
            "deduction_identity": all(
                abs(sum(x["loss"] for x in s["key_deductions"] if x["type"] == "分项加权损失")
                    - s["deduction_total"]) <= 0.02 for s in results),
            "llm_output_verbatim": all(s["llm_reason"] == llm_scores[s["id"]]["reason"]
                                       for s in results if s["id"] in llm_scores),
            "top_all_qualified": all(s["qualified"] for s in top),
        },
        "priced_records": sum(1 for s in results if s["avg_price"] is not None),
        "unit_price_records": sum(1 for s in results if s["price_is_unit"]),
        "llm_scored_records": len(llm_scores),
        "elapsed_seconds": round(time.time() - t0, 2),
        "reproduce_command": "python code/taste_match.py --profile code/config/taste_profile.json "
                             "--rules code/config/scoring_rules.json --data data/processed/food_dataset.json",
    }

    if write_output:
        emb.save(OUTPUT / "taste_match_embedding.pkl")
        save_json({"meta": meta, "results": results, "top": top}, OUTPUT / "taste_match_result.json")
        save_json(meta, OUTPUT / "taste_match_meta.json")
        write_csv(results)
        write_md(results, top, meta, p, rules, rr, emb, llm_scores)
    return {"meta": meta, "results": results, "top": top, "rerank": rr}


def write_csv(results: list[dict]) -> None:
    cols = ["rank", "id", "name", "district", "address", "category", "avg_price",
            "price_basis", "price_is_unit", "flavor", "taste_sim", "taste_sim_raw",
            "value_score", "rule_score", "llm_score", "llm_score_raw", "total_score",
            "qualified", "recommended", "failed_gates", "llm_reason",
            "key_match_reasons", "key_deductions", "rule_basis", "source_urls"]
    with (OUTPUT / "taste_match_result.csv").open("w", encoding="utf-8-sig", newline="") as f:
        wcsv = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        wcsv.writeheader()
        for s in results:
            row = dict(s)
            for key in ("key_match_reasons", "key_deductions", "rule_basis"):
                row[key] = " | ".join(str(x.get("text", x.get("effect", ""))) for x in s[key])
            row["failed_gates"] = " | ".join(s["failed_gates"])
            row["source_urls"] = " | ".join(s["source_urls"])
            wcsv.writerow(row)


def write_md(results, top, meta, p, rules, rr, emb, llm_scores) -> None:
    L: list[str] = [
        "# 衡阳店铺个性化口味匹配与打分结果", "",
        f"- 运行时间：{meta['run_time']}",
        f"- 口味偏好：`{p.get('profile_name', '未提供')}`（{meta['profile']}）",
        f"- 评分规则：`{rules.get('rule_name', '未提供')}`（{meta['rules']}）",
        f"- 待筛选店铺资料：{meta['dataset']}，共 {meta['total_records']} 条",
        f"- 向量嵌入后端：`{emb.backend}`，固定种子 {meta['seed']}，模型已持久化到 `output/taste_match_embedding.pkl`",
        f"- 本地大模型通道：`{rr['backend']}`（{rr['status']}，调用 {rr['calls']} 次，耗时 {rr['seconds']}s）",
        f"- 既定前提：会调用本地大模型；模型分析数据（原始数值、措辞、字段、顺序、格式）原样落盘与呈现，不改写、不润色、不优化、不美化、不补全、不重新组织。",
        f"- 归一化权重：{json.dumps(meta['weights_normalized'], ensure_ascii=False)}",
        f"- 生效筛选阈值：{json.dumps(meta['thresholds_effective'], ensure_ascii=False)}",
        f"- 硬过滤后候选 {meta['kept_after_hard_filter']} 家（剔除 {meta['dropped']} 家）；"
        f"通过筛选阈值 {meta['qualified_count']} 家；榜单取其中总分最高的 {meta['top_count']} 家",
        f"- 价格口径：{meta['priced_records']} 家有价格、{meta['kept_after_hard_filter'] - meta['priced_records']} 家缺失"
        f"（性价比按中性 0.45 处理，未猜值）；其中 {meta['unit_price_records']} 家为「单品一碗价」而非人均，已逐条透出 price_basis，未做换算",
        "", "## 一、匹配总分榜单（按总分降序）", "",
        "| 排名 | 店铺名称 | 区域 | 人均 | 总分 | 口味匹配分 | 性价比分 | 规则分 | 大模型分 | 通过阈值 | 推荐 |",
        "|---:|---|---|---:|---:|---:|---:|---:|---:|:---:|:---:|",
    ]
    for s in top:
        L.append(f"| {s['rank']} | {s['name']} | {s['district']} | "
                 f"{s['avg_price'] if s['avg_price'] is not None else '未知'} | "
                 f"**{s['total_score']:.2f}** | {s['taste_sim']:.4f} | {s['value_score']:.4f} | "
                 f"{s['rule_score']:.4f} | {s['llm_score']:.4f} | "
                 f"{'是' if s['qualified'] else '否'} | {'是' if s['recommended'] else '否'} |")

    L += ["", "## 二、关键匹配理由 / 主要扣分点 / 对应评分规则依据", ""]
    for s in top:
        L += [f"### {s['rank']}. {s['name']}（总分 {s['total_score']:.2f}）", "",
              f"- 总分计算式：`{next(x['value'] for x in s['rule_basis'] if x['path'] == 'total_score 计算式')}`",
              "- **关键匹配理由**"]
        for x in s["key_match_reasons"]:
            L.append(f"  - [{x['type']}] {x['text']}")
        L.append("- **主要扣分点**")
        for x in s["key_deductions"][:8]:
            L.append(f"  - [{x['type']}] {x['text']}")
        L.append("- **对应评分规则依据**")
        for x in s["rule_basis"]:
            L.append(f"  - `{x['path']}` = `{x['value']}` → {x['effect']}")
        L.append("")

    L += ["## 三、筛选阈值与权重调整说明", "",
          "- 权重来自 `scoring_rules.json` 的 `weights`，自动归一化后参与总分；替换该文件即可调整权重。",
          "- 筛选阈值来自 `thresholds`：`min_taste_sim` / `min_value_score` 为硬门槛，"
          "`high_taste_label` / `high_value_label` 为推荐标签，另支持可选 `min_total_score` / `min_rule_score`。",
          f"- 口味偏好中的 `require_high_value` / `require_high_taste` 为真时，会把标签阈值升级为硬门槛；"
          f"本次升级项：{json.dumps(meta['extra_gates_from_profile'], ensure_ascii=False)}，"
          f"原始阈值见 `output/taste_match_meta.json` 的 `thresholds_raw`。",
          "- 阈值在本流程中真正参与筛选：榜单只从 `qualified=true` 的店铺中按总分排序产生；"
          "`failed_gates` 逐条记录未达标门槛。",
          f"- 本次 `threshold_relaxed` = {meta['threshold_relaxed']}"
          "（若为 True 表示通过阈值的店铺数不足 topk，榜单未被补足，宁缺毋滥）。",
          "", "## 四、本地大模型原始输出（原样）", "",
          f"以下内容为本地开源大模型 `{rules.get('llm', {}).get('model', 'qwen3.5:9b')}` 原始输出，未经任何编辑；"
          "按模型返回顺序原样呈现，不改写、不润色、不优化、不美化、不补全、不重新组织，"
          "不加省略号、不截断长理由、不替换为摘要、不与第二节「关键匹配理由」合并。", "",
          "| 门店 id | 门店名称 | score（原始 0-10） | reason（原始措辞） |", "|---|---|---:|---|"]
    names = {s["id"]: s["name"] for s in results}
    # 保持模型返回的顺序（字典插入序即模型输出顺序）
    for sid, lj in llm_scores.items():
        L.append(f"| {sid} | {names.get(sid, '')} | {lj['score']} | {lj['reason']} |")

    L += ["", "## 五、可复现性与已知限制", "",
          f"- 复现命令：`{meta['reproduce_command']}`",
          f"- 环境变量与生效配置记录在 `output/taste_match_meta.json`；嵌入模型持久化在 `output/taste_match_embedding.pkl`；seed={meta['seed']}。",
          "- 口味相似度在候选集内做 min-max 归一化属打分算法层，原始余弦保留在 `taste_sim_raw`；不改动模型文件与模型输出。",
          "- 价格缺失未猜值，性价比按中性 0.45 处理并标注；「单品一碗价」口径未换算，性价比分可能偏高。",
          "- 本流程不新增网页采集；待筛选店铺资料来自前序已核实、已脱敏的结构化数据集，来源见每条 `source_urls`。",
          ""]
    (OUTPUT / "taste_match_result.md").write_text("\n".join(L), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description="个性化店铺口味匹配与打分（会调用本地大模型）")
    ap.add_argument("--profile", default=str(DEF_PROFILE))
    ap.add_argument("--rules", default=str(DEF_RULES))
    ap.add_argument("--data", default=str(DEF_DATA))
    ap.add_argument("--topk", type=int, default=None)
    ap.add_argument("--no-llm", action="store_true", help="仅用于对照实验，非既定前提")
    ap.add_argument("--embed-method", default=None)
    a = ap.parse_args()
    out = run(Path(a.profile), Path(a.rules), Path(a.data), a.topk, a.no_llm,
              a.embed_method)
    m = out["meta"]
    print(f"[taste_match] 完成：候选 {m['kept_after_hard_filter']} 家，"
          f"通过阈值 {m['qualified_count']} 家，榜单 {m['top_count']} 家，"
          f"嵌入={m['embed_backend']}，LLM={m['llm_status']}（{m['llm_calls']} 次），"
          f"耗时 {m['elapsed_seconds']}s")
    for s in out["top"][:10]:
        print(f"  {s['rank']:>2}. {s['name']:<20} 总分{s['total_score']:>6.2f}  "
              f"口味{s['taste_sim']:.2f} 性价比{s['value_score']:.2f}  "
              f"扣分点{len(s['key_deductions'])}条 依据{len(s['rule_basis'])}条")


if __name__ == "__main__":
    main()

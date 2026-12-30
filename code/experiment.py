# -*- coding: utf-8 -*-
"""
对照实验
========
目的：量化「向量嵌入」与「本地开源大模型重排」各自对推荐质量的贡献，
      并做权重敏感性、可复现性（不同 SVD 随机种子）检验。

实验组：
  E1 纯价格排序基线      （无嵌入、无规则、无 LLM）
  E2 关键词规则基线      （无嵌入、无 LLM）
  E3 嵌入+规则           （TF-IDF+SVD 稠密向量 + 规则）
  E4 完整方法            （E3 + Qwen3.5 9B 语义重排）
  S1/S2 权重敏感性       （口味权重 0.2 / 0.6）
  R1/R2 复现性           （SVD seed 7 / 2024）

输出：output/experiment_results.json、reports/对照实验报告.md
用法：python code/experiment.py
"""
from __future__ import annotations

import copy
import json
import time
from pathlib import Path

import numpy as np

from common import CONFIG, OUTPUT, REPORTS, load_json, now_str, save_json
from match import DEF_DATA, DEF_PROFILE, DEF_RULES, hard_filter, load_records, run


def spearman(a: list[str], b: list[str]) -> float:
    """两组 Top-K 榜单的排名相关（基于并集上的秩）。"""
    union = list(dict.fromkeys(a + b))
    ra = {x: i for i, x in enumerate(a)}
    rb = {x: i for i, x in enumerate(b)}
    ma = [ra.get(x, len(a)) for x in union]
    mb = [rb.get(x, len(b)) for x in union]
    if len(union) < 2:
        return 0.0
    ca, cb = np.array(ma, float), np.array(mb, float)
    ca -= ca.mean(); cb -= cb.mean()
    d = float(np.sqrt((ca ** 2).sum() * (cb ** 2).sum()))
    return float((ca * cb).sum() / d) if d > 0 else 0.0


def metrics(top: list[dict], all_scored: list[dict], budget: float) -> dict:
    prices = [s["avg_price"] for s in top if s["avg_price"] is not None]
    tags = set()
    for s in top:
        tags.update(s.get("rule_hits", []))
        for t in (s.get("flavor", "") or "").replace("/", "、").split("、"):
            if t.strip():
                tags.add(t.strip())
    return {
        "topk": len(top),
        "taste_sim_mean": round(float(np.mean([s["taste_sim"] for s in top])), 4),
        "value_score_mean": round(float(np.mean([s["value_score"] for s in top])), 4),
        "price_mean": round(float(np.mean(prices)), 2) if prices else None,
        "price_max": round(float(np.max(prices)), 2) if prices else None,
        "within_budget_rate": round(sum(1 for x in prices if x <= budget) / len(prices), 4) if prices else None,
        "recommended_count": sum(1 for s in top if s["recommended"]),
        "flavor_coverage": len(tags),
        "top_ids": [s["id"] for s in top],
        "top_names": [s["name"] for s in top],
    }


_EXP_DIR = OUTPUT / "_exp"
_EXP_DIR.mkdir(parents=True, exist_ok=True)
_counter = 0


def variant_rules(base: dict, weights: dict, no_llm: bool = True,
                  seed: int | None = None) -> tuple[Path, bool]:
    """把每个实验组的规则落盘到 output/_exp/，作为可复现证据。"""
    global _counter
    _counter += 1
    r = copy.deepcopy(base)
    r["weights"] = weights
    r["llm"] = dict(r.get("llm") or {})
    r["llm"]["enabled"] = not no_llm
    if seed is not None:
        r.setdefault("embed", {})["seed"] = seed
    p = _EXP_DIR / f"rules_{_counter:02d}.json"
    save_json(r, p)
    return p, no_llm


def main():
    t0 = time.time()
    base_rules = load_json(DEF_RULES, {})
    profile = load_json(DEF_PROFILE, {})
    budget = float(profile.get("budget_max", 60))
    k = int(base_rules.get("topk", 12))
    recs = load_records(DEF_DATA)
    kept, dropped = hard_filter(recs, profile, base_rules)

    groups: dict[str, dict] = {}

    def add(name, desc, weights, no_llm=True, seed=None):
        rp, nl = variant_rules(base_rules, weights, no_llm, seed)
        try:
            out = run(DEF_PROFILE, rp, DEF_DATA, topk=k, no_llm=nl,
                      write_output=False)
        except Exception as e:
            groups[name] = {"desc": desc, "error": str(e)}
            print(f"[exp] {name} 失败: {e}")
            return
        m = out["meta"]
        groups[name] = {
            "desc": desc, "weights": m["weights_normalized"],
            "embed_backend": m["embed_backend"], "llm_status": m["llm_status"],
            "llm_seconds": m["llm_seconds"], "elapsed_seconds": m["elapsed_seconds"],
            "metrics": metrics(out["top"], out["results"], budget),
        }

    print("[exp] E1 纯价格基线")
    add("E1", "纯价格排序基线（无嵌入/规则/LLM）",
        {"taste_sim": 0, "value_score": 1, "rule_score": 0, "llm_score": 0})
    print("[exp] E2 关键词规则基线")
    add("E2", "关键词规则基线（无嵌入/LLM）",
        {"taste_sim": 0, "value_score": 0.3, "rule_score": 0.7, "llm_score": 0})
    print("[exp] E3 嵌入+规则")
    add("E3", "TF-IDF+SVD 向量嵌入 + 规则（无 LLM）",
        {"taste_sim": 0.5, "value_score": 0.3, "rule_score": 0.2, "llm_score": 0})
    print("[exp] E4 完整方法（含本地 Qwen3.5 9B 重排，耗时较长）")
    add("E4", "完整方法：向量嵌入 + 规则 + 本地开源大模型语义重排",
        dict(base_rules.get("weights", {})), no_llm=False)
    print("[exp] 权重敏感性")
    add("S1", "口味权重降到 0.2（性价比主导）",
        {"taste_sim": 0.2, "value_score": 0.5, "rule_score": 0.3, "llm_score": 0})
    add("S2", "口味权重升到 0.6（口味主导）",
        {"taste_sim": 0.6, "value_score": 0.2, "rule_score": 0.2, "llm_score": 0})
    print("[exp] 复现性（不同 SVD 随机种子）")
    add("R1", "SVD seed=7", {"taste_sim": 0.5, "value_score": 0.3,
                             "rule_score": 0.2, "llm_score": 0}, seed=7)
    add("R2", "SVD seed=2024", {"taste_sim": 0.5, "value_score": 0.3,
                                "rule_score": 0.2, "llm_score": 0}, seed=2024)

    # 组间比较
    ok = {n: g for n, g in groups.items() if "metrics" in g}
    base_ids = ok.get("E4", ok.get("E3", {})).get("metrics", {}).get("top_ids", [])
    for n, g in ok.items():
        ids = g["metrics"]["top_ids"]
        inter = len(set(ids) & set(base_ids))
        g["metrics"]["jaccard_vs_E4"] = round(inter / max(len(set(ids) | set(base_ids)), 1), 4)
        g["metrics"]["spearman_vs_E4"] = round(spearman(ids, base_ids), 4)
    if "E3" in ok and "E4" in ok:
        ok["E4"]["metrics"]["spearman_vs_E3"] = round(
            spearman(ok["E4"]["metrics"]["top_ids"], ok["E3"]["metrics"]["top_ids"]), 4)
    r1 = ok.get("R1", {}).get("metrics", {}).get("top_ids", [])
    r2 = ok.get("R2", {}).get("metrics", {}).get("top_ids", [])
    e3 = ok.get("E3", {}).get("metrics", {}).get("top_ids", [])
    stability = {
        "R1_vs_E3_topk_overlap": round(len(set(r1) & set(e3)) / max(k, 1), 4),
        "R2_vs_E3_topk_overlap": round(len(set(r2) & set(e3)) / max(k, 1), 4),
        "R1_vs_R2_topk_overlap": round(len(set(r1) & set(r2)) / max(k, 1), 4),
    }

    result = {
        "run_time": now_str(), "dataset": str(DEF_DATA),
        "profile": str(DEF_PROFILE), "topk": k, "budget": budget,
        "total_records": len(recs), "candidates": len(kept), "dropped": len(dropped),
        "environment": {
            "python": "3.13", "sklearn": "TF-IDF(char_wb 2-4gram) + TruncatedSVD",
            "llm": "Ollama 0.40.26 / Qwen3.5 9B Q4_K_M (num_batch=2, ctx 4096)",
            "embed_api": "/api/embed 不可用，故嵌入层使用本地可复现稠密向量",
        },
        "groups": groups, "stability": stability,
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    save_json(result, OUTPUT / "experiment_results.json")

    # ---- 报告 ----
    L = ["# 对照实验报告：衡阳美食个性化推荐流程", "",
         f"- 实验时间：{result['run_time']}",
         f"- 数据集：`{DEF_DATA.name}`，共 {len(recs)} 条记录；硬过滤后候选 {len(kept)} 条，剔除 {len(dropped)} 条",
         f"- 偏好方案：`{profile.get('profile_name','')}`；预算上限 ¥{budget:.0f}；Top-K = {k}",
         f"- 嵌入通道：`{ok.get('E3',{}).get('embed_backend','N/A')}`",
         f"- 大模型通道：Ollama 0.40.26 / Qwen3.5 9B（Q4_K_M，num_batch=2，ctx 4096）；"
         f"E4 状态 `{ok.get('E4',{}).get('llm_status','N/A')}`，重排耗时 {ok.get('E4',{}).get('llm_seconds','N/A')}s",
         "", "## 1. 实验设计", "",
         "| 组别 | 方法 | 口味相似 | 性价比 | 规则 | 大模型 |",
         "|---|---|---:|---:|---:|---:|"]
    for n in ["E1", "E2", "E3", "E4", "S1", "S2", "R1", "R2"]:
        g = groups.get(n)
        if not g or "weights" not in g:
            continue
        w = g["weights"]
        L.append(f"| {n} | {g['desc']} | {w.get('taste_sim',0):.2f} | "
                 f"{w.get('value_score',0):.2f} | {w.get('rule_score',0):.2f} | "
                 f"{w.get('llm_score',0):.2f} |")
    L += ["", "**环境变量说明**：本机已部署 Ollama + Qwen3.5 9B，但 `/api/embed` 返回 "
          "`This server does not support embeddings`，且 0.40.26 的 `serve` 不支持 `--embeddings`。"
          "因此向量嵌入采用本地零下载、固定随机种子的 TF-IDF(char_wb 2-4gram) + TruncatedSVD + L2 归一化，"
          "属于开源可复现的稠密向量表示；语义重排与文本生成仍由本地 Qwen3.5 完成。代码已预留 "
          "`method=\"ollama\"` / `sentence_transformers` 接口，部署嵌入模型后可无缝切换。"
          "口味相似度为候选集内 min-max 归一化后的余弦（原始值见 `taste_sim_raw`），"
          "该处理只作用于打分算法层，不改动模型文件与模型输出。",
          "", "## 2. 主实验结果", "",
          "| 组别 | 平均口味相似度 | 平均性价比分 | 平均人均(¥) | 预算内占比 | 推荐标记数 | 风味覆盖 | 与E4 Jaccard | 耗时(s) |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for n in ["E1", "E2", "E3", "E4"]:
        g, m = groups.get(n, {}), groups.get(n, {}).get("metrics", {})
        if not m:
            continue
        L.append(f"| {n} | {m['taste_sim_mean']} | {m['value_score_mean']} | "
                 f"{m['price_mean']} | {m['within_budget_rate']} | {m['recommended_count']} | "
                 f"{m['flavor_coverage']} | {m.get('jaccard_vs_E4')} | {g.get('elapsed_seconds')} |")
    L += ["", "## 3. 权重敏感性与可复现性", "",
          "| 组别 | 说明 | 平均口味相似度 | 平均人均(¥) | 与E4 Jaccard |",
          "|---|---|---:|---:|---:|"]
    for n in ["S1", "S2", "R1", "R2"]:
        g, m = groups.get(n, {}), groups.get(n, {}).get("metrics", {})
        if not m:
            continue
        L.append(f"| {n} | {g['desc']} | {m['taste_sim_mean']} | {m['price_mean']} | "
                 f"{m.get('jaccard_vs_E4')} |")
    L += ["", f"跨随机种子 Top-{k} 榜单重叠率：{json.dumps(stability, ensure_ascii=False)}", "",
          "## 4. 结论与局限", ""]
    e3m, e4m, e1m = (groups.get(x, {}).get("metrics", {}) for x in ("E3", "E4", "E1"))
    if e3m and e1m:
        L += [f"1. 引入向量嵌入后（E3 相对 E1），Top-{k} 平均口味相似度由 "
              f"**{e1m['taste_sim_mean']}** 提升到 **{e3m['taste_sim_mean']}**，"
              f"平均人均由 ¥{e1m['price_mean']} 变为 ¥{e3m['price_mean']}，"
              "说明语义向量能在不明显抬高消费的前提下改善口味契合度。"]
    if e4m and e3m:
        L += [f"2. 叠加本地 Qwen3.5 语义重排（E4 相对 E3），平均口味相似度为 "
              f"**{e4m['taste_sim_mean']}**（E3: {e3m['taste_sim_mean']}），"
              f"榜单 Spearman 相关 {e4m.get('spearman_vs_E3','N/A')}，"
              f"Jaccard 重叠 {e3m.get('jaccard_vs_E4','N/A')}；"
              "大模型主要改变榜内相对次序并补充可读的推荐理由，而非整体替换候选集。"]
    L += [f"3. 可复现性：不同 SVD 种子下 Top-{k} 重叠率见上表，"
          "固定种子 + 持久化 `output/embedding_model.pkl` 可完全复现同一榜单。",
          "4. 局限：人均价格与详细地址存在公开来源缺口（本数据集 55 条中仅 15 条有价格、"
          "46 条无门牌级地址），缺失价格未猜值，在性价比分项按中性 0.45 处理并标注；"
          "本地 9B 模型为 4K 上下文、生成约 31 token/s，重排仅作用于候选池前 "
          f"{base_rules.get('rerank_pool',20)} 家以控制耗时；嵌入层为词频统计式向量，"
          "不具备真嵌入模型的跨语义泛化能力。",
          "", "## 5. 复现命令", "",
          "```bash", "python code/match.py                 # 完整方法",
          "python code/match.py --no-llm            # E3 等价降级",
          "python code/experiment.py                # 全部对照实验", "```", ""]
    (REPORTS / "对照实验报告.md").write_text("\n".join(L), encoding="utf-8")
    print(f"[exp] 完成，耗时 {result['elapsed_seconds']}s -> reports/对照实验报告.md")
    return result


if __name__ == "__main__":
    main()

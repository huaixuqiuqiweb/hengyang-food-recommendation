# -*- coding: utf-8 -*-
"""以用户口味细则为筛选标准的个性化店铺口味匹配与打分（严格只读版）。

红线（本文件强制遵守）：
  1. 向量嵌入：只读加载已持久化的 output/taste_match_embedding.pkl，
     仅调用 encode() 做 transform；绝不 fit() / save()，不写任何 .pkl。
  2. 本地大模型：只通过 /api/chat 发起推理调用（llm_rerank），
     不修改、不更新、不训练、不微调模型，不写 D:/OllamaModels 下任何数据，
     不覆盖已落盘的 output/taste_match_result.json 等模型产出文件。
  3. 结果只写入新建文件 output/personal_match_result.json/.csv/.md。
  4. 店铺、价格、口味信息一律取自 data/processed/food_dataset.json，
     不猜值、不编造；缺失项显式标注。

用法：
  python code/personal_match.py
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from common import (CONFIG, DATA_PROCESSED, OUTPUT, ROOT, LocalEmbedder, LocalLLM,
                    cosine_matrix, llm_rerank, load_json, now_str, set_seed)
from match import (load_records, shop_text, profile_text, to_float, value_score,
                   rule_score, normalize_weights, hard_filter)
from taste_match import (SUB_ITEMS, key_match_reasons, key_deductions,
                         rule_basis, total_formula)

DEF_PROFILE = CONFIG / "taste_profile.json"
DEF_RULES = CONFIG / "scoring_rules.json"
DEF_DATA = DATA_PROCESSED / "food_dataset.json"
EMB_PKL = OUTPUT / "taste_match_embedding.pkl"          # 只读：现有向量嵌入数据
LLM_DATA_FILE = OUTPUT / "taste_match_result.json"      # 只读：已落盘本地大模型数据

OUT_JSON = OUTPUT / "personal_match_result.json"
OUT_CSV = OUTPUT / "personal_match_result.csv"
OUT_MD = OUTPUT / "personal_match_result.md"

# 只读护栏：运行前后对这些路径做快照比对，确认零写入
PROTECTED = [
    EMB_PKL,
    LLM_DATA_FILE,
    OUTPUT / "taste_match_meta.json",
    CONFIG / "taste_profile.json",
    CONFIG / "scoring_rules.json",
    DEF_DATA,
    Path("D:/OllamaModels"),          # 目录级：只记录文件名/大小/mtime，不读 6.2G 内容
]


def snapshot(paths: list[Path]) -> dict:
    """只读快照：文件记录 size/mtime/md5；目录记录成员 size/mtime 清单。"""
    out: dict = {}
    for p in paths:
        p = Path(p)
        if p.is_dir():
            out[str(p)] = ("__dir__", tuple(sorted(
                (str(q.relative_to(p)), q.stat().st_size, q.stat().st_mtime_ns)
                for q in p.rglob("*") if q.is_file())))
        elif p.is_file():
            st = p.stat()
            digest = (hashlib.md5(p.read_bytes()).hexdigest()
                      if st.st_size < 20_000_000 else "__size_mtime_only__")
            out[str(p)] = ("__file__", st.st_size, st.st_mtime_ns, digest)
        else:
            out[str(p)] = ("__absent__",)
    return out


def diff_snapshot(a: dict, b: dict) -> list[str]:
    return [k for k in set(a) | set(b) if a.get(k) != b.get(k)]


def missing_fields(r: dict, s: dict) -> list[str]:
    """只标注数据集里确实缺失/不可用的项，不补值、不猜值。"""
    out: list[str] = []
    if s["avg_price"] is None:
        out.append("avg_price：无公开人均价格，未猜值")
    if s["price_is_unit"]:
        out.append("price_basis：为单品一碗价而非人均，未换算")
    addr = str(r.get("address") or "")
    if not addr or any(k in addr for k in ("未给出", "无门牌", "无街道门牌", "未标注")):
        out.append("address：无门牌级地址")
    if not r.get("district"):
        out.append("district：区域未标注")
    if not r.get("flavor"):
        out.append("flavor：口味描述缺失")
    if not r.get("taste_tags"):
        out.append("taste_tags：口味标签缺失")
    if not r.get("honors"):
        out.append("honors：榜单/荣誉缺失")
    return out


def main():
    ap = argparse.ArgumentParser(description="个性化口味匹配与打分（严格只读模型/向量数据）")
    ap.add_argument("--profile", default=str(DEF_PROFILE))
    ap.add_argument("--rules", default=str(DEF_RULES))
    ap.add_argument("--data", default=str(DEF_DATA))
    ap.add_argument("--topk", type=int, default=None)
    a = ap.parse_args()

    t0 = time.time()
    before = snapshot(PROTECTED)

    p = load_json(a.profile, default={}) or {}
    rules = load_json(a.rules, default={}) or {}
    recs = load_records(Path(a.data))
    if not recs:
        raise RuntimeError(f"数据集为空：{a.data}")
    ecfg = rules.get("embed") or {}
    seed = int(ecfg.get("seed", 42))
    set_seed(seed)

    # 1) 硬过滤（只读数据集）
    kept, dropped = hard_filter(recs, p, rules)

    # 2) 只读使用现有向量嵌入数据：load -> encode，不 fit / 不 save
    if not EMB_PKL.exists():
        raise RuntimeError(f"缺少现有向量嵌入数据：{EMB_PKL}")
    emb = LocalEmbedder.load(EMB_PKL)
    if not emb._fitted:
        raise RuntimeError("现有嵌入对象未 fitted，只读流程拒绝 fit()")
    texts = [shop_text(r) for r in kept]
    ptxt = profile_text(p)
    pv, sv = emb.encode([ptxt]), emb.encode(texts)
    raw_sims = cosine_matrix(sv, pv).reshape(-1)
    lo, hi = float(raw_sims.min()), float(raw_sims.max())
    sims = ((raw_sims - lo) / (hi - lo)) if hi > lo + 1e-9 else np.full_like(raw_sims, 0.5)

    # 3) 调用本地大模型推理能力（仅 /api/chat，不写模型数据）
    lcfg = rules.get("llm") or {}
    llm = LocalLLM(model=lcfg.get("model", "qwen3.5:9b"),
                   base_url=lcfg.get("base_url", "http://127.0.0.1:11434"),
                   enabled=bool(lcfg.get("enabled", True)))
    topn = int(rules.get("rerank_pool", 20))
    order = np.argsort(-sims)[:topn]
    pool = [{"id": kept[i]["id"], "name": kept[i]["name"],
             "avg_price": kept[i].get("avg_price"), "flavor": kept[i].get("flavor", ""),
             "background": kept[i].get("background", ""),
             "category": kept[i].get("category", "")} for i in order]
    rr = llm_rerank(llm, ptxt, rules, pool)
    llm_scores = rr["scores"]

    # 4) 权重 / 阈值 / 价格参数（来自用户提供的评分规则）
    w = normalize_weights(rules.get("weights", {}), rr["status"] == "ok",
                          float(rules.get("llm_weight_if_unavailable", 0.0)))
    th = dict(rules.get("thresholds", {}) or {})
    budget = to_float(p.get("budget_max")) or 60.0
    sweet = to_float(p.get("price_sweet_spot")) or 18.0
    k = a.topk or int(rules.get("topk", 12))
    extra_gates: dict[str, float] = {}
    if p.get("require_high_value"):
        extra_gates["min_value_score"] = float(th.get("high_value_label", 0.55))
    if p.get("require_high_taste"):
        extra_gates["min_taste_sim"] = float(th.get("high_taste_label", 0.35))
    th_eff = dict(th)
    for g, v in extra_gates.items():
        th_eff[g] = max(float(th.get(g, 0)), v)

    # 5) 四分项打分 + 可解释字段 + 缺失项标注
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
        gates = {"min_taste_sim": s_taste, "min_value_score": s_value}
        failed = [g for g, v in gates.items() if v < float(th_eff.get(g, 0))]
        if "min_total_score" in th and total < float(th["min_total_score"]):
            failed.append("min_total_score")
        if "min_rule_score" in th and s_rule < float(th["min_rule_score"]):
            failed.append("min_rule_score")
        qualified = not failed
        s = {
            "rank": 0, "id": r["id"], "name": r["name"],
            "district": r.get("district", ""), "address": r.get("address", ""),
            "category": r.get("category", ""), "avg_price": price,
            "price_basis": r.get("price_basis", ""),
            "price_is_unit": str(r.get("price_basis", "")).startswith("单品"),
            "flavor": r.get("flavor", ""), "background": r.get("background", ""),
            "honors": r.get("honors", []), "lat": r.get("lat"), "lng": r.get("lng"),
            "taste_sim": round(s_taste, 4),
            "taste_match_score": round(s_taste * 100, 2),
            "taste_sim_raw": round(float(raw_sims[i]), 4),
            "value_score": s_value,
            "value_match_score": round(s_value * 100, 2),
            "rule_score": s_rule,
            "llm_score": round(s_llm, 4),
            "llm_score_raw": (lj["score"] if lj else None),
            "llm_reason": (lj["reason"] if lj else None),
            "total_score": round(total, 2),
            "deduction_total": round(100.0 - total, 2),
            "high_value": s_value >= float(th.get("high_value_label", 0.55)),
            "high_taste": s_taste >= float(th.get("high_taste_label", 0.35)),
            "qualified": qualified, "failed_gates": failed,
            "filter_reasons": [f"未达 thresholds.{g}={th_eff.get(g)}（实测 {gates[g]:.4f}）"
                               for g in failed],
            "recommended": bool(qualified and
                                s_value >= float(th.get("high_value_label", 0.55)) and
                                s_taste >= float(th.get("high_taste_label", 0.35))),
            "rule_hits": hits,
            "reason": (lj["reason"] if lj and lj.get("reason") else
                       ("；".join(hits[:3]) or f"口味相似度 {s_taste:.2f}，性价比 {s_value:.2f}")),
            "source_urls": r.get("source_urls", []),
        }
        s["key_match_reasons"] = key_match_reasons(s, lj, w)
        s["key_deductions"] = key_deductions(s, r, p, rules, w, lj, th_eff)
        s["rule_basis"] = rule_basis(s, rules, w, th_eff, p, emb.backend, rr,
                                     total_formula(s, w))
        s["missing_fields"] = missing_fields(r, s)   # 明确标注缺失项，不补值
        results.append(s)

    results.sort(key=lambda x: -x["total_score"])
    for idx, s in enumerate(results):
        s["rank"] = idx + 1
    qualified_list = [s for s in results if s["qualified"]]
    top = qualified_list[:k]
    for idx, s in enumerate(top):
        s["board_rank"] = idx + 1          # 榜单内名次；rank 保留全量名次供追溯

    after = snapshot(PROTECTED)
    diffs = diff_snapshot(before, after)
    guard = {"protected": [str(x) for x in PROTECTED], "unchanged": not diffs,
             "differences": diffs,
             "embed_mode": "readonly_load_encode（只 load + encode，无 fit / 无 save）",
             "llm_mode": "inference_only（仅 /api/chat 推理，未写模型数据）"}

    meta = {
        "run_time": now_str(),
        "profile": str(a.profile), "rules": str(a.rules), "dataset": str(a.data),
        "profile_name": p.get("profile_name"), "rule_name": rules.get("rule_name"),
        "seed": seed, "embed_backend": emb.backend,
        "llm_backend": rr["backend"], "llm_status": rr["status"],
        "llm_calls": rr["calls"], "llm_seconds": rr["seconds"],
        "llm_assumption": "既定前提：会调用本地大模型；模型产出原样呈现，不改写/不润色/不优化/不美化/不补全/不重新组织",
        "readonly_guard": guard,
        "taste_sim_normalization": "minmax_over_candidates（打分算法层；原始余弦保留在 taste_sim_raw）",
        "weights_normalized": w, "thresholds_effective": th_eff, "thresholds_raw": th,
        "extra_gates_from_profile": extra_gates,
        "hard_filters_effective": rules.get("hard_filters", {}),
        "budget_max": p.get("budget_max"), "price_sweet_spot": p.get("price_sweet_spot"),
        "rerank_pool": topn, "topk": k,
        "total_records": len(recs), "kept_after_hard_filter": len(kept),
        "dropped": len(dropped),
        "drop_reasons": [{"name": d["name"], "reason": d["_drop_reason"]} for d in dropped],
        "qualified_count": len(qualified_list), "top_count": len(top),
        "threshold_shortfall": max(0, k - len(qualified_list)),
        "priced_records": sum(1 for s in results if s["avg_price"] is not None),
        "unit_price_records": sum(1 for s in results if s["price_is_unit"]),
        "llm_scored_records": len(llm_scores),
        "missing_summary": {
            "avg_price": sum(1 for s in results if s["avg_price"] is None),
            "address_no_doorplate": sum(1 for s in results
                                        if any(x.startswith("address：") for x in s["missing_fields"])),
            "district": sum(1 for s in results
                            if any(x.startswith("district：") for x in s["missing_fields"])),
            "flavor": sum(1 for s in results
                          if any(x.startswith("flavor：") for x in s["missing_fields"])),
            "taste_tags": sum(1 for s in results
                              if any(x.startswith("taste_tags：") for x in s["missing_fields"])),
            "honors": sum(1 for s in results
                          if any(x.startswith("honors：") for x in s["missing_fields"])),
        },
        "common_limit_note": "全量记录 geo_precision 均为「行政区中心近似(GCJ-02)」，坐标为区级近似、非门牌精确定位；未编造新坐标。",
        "self_check": {
            "readonly_unchanged": not diffs,
            "deduction_identity": all(
                abs(sum(x["loss"] for x in s["key_deductions"] if x["type"] == "分项加权损失")
                    - s["deduction_total"]) <= 0.02 for s in results),
            "llm_output_verbatim": all(s["llm_reason"] == llm_scores[s["id"]]["reason"]
                                       for s in results if s["id"] in llm_scores),
            "top_all_qualified": all(s["qualified"] for s in top),
            "top_sorted_desc": all(top[i]["total_score"] >= top[i + 1]["total_score"]
                                   for i in range(len(top) - 1)),
        },
        "files_written": [str(OUT_JSON), str(OUT_CSV), str(OUT_MD)],
        "elapsed_seconds": round(time.time() - t0, 2),
        "reproduce_command": "python code/personal_match.py",
    }

    # 6) 只写新文件（不覆盖任何已有交付 / 模型 / 向量数据）
    OUT_JSON.write_text(json.dumps({"meta": meta, "results": results, "top": top},
                                   ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    cols = ["rank", "id", "name", "district", "address", "category", "avg_price",
            "price_basis", "price_is_unit", "flavor", "taste_sim", "taste_sim_raw",
            "value_score", "rule_score", "llm_score", "llm_score_raw", "total_score",
            "qualified", "recommended", "failed_gates", "missing_fields", "llm_reason",
            "key_match_reasons", "key_deductions", "rule_basis", "source_urls"]
    with OUT_CSV.open("w", encoding="utf-8-sig", newline="") as f:
        wcsv = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        wcsv.writeheader()
        for s in results:
            row = dict(s)
            for key in ["failed_gates", "missing_fields", "source_urls",
                        "key_match_reasons", "key_deductions", "rule_basis"]:
                row[key] = " | ".join(
                    (x if isinstance(x, str) else json.dumps(x, ensure_ascii=False))
                    for x in (s.get(key) or []))
            wcsv.writerow(row)
    write_md(results, top, meta, p, rules, rr, llm_scores)

    print(f"[personal_match] 完成：候选 {len(kept)} 家，通过阈值 {len(qualified_list)} 家，"
          f"榜单 {len(top)} 家，嵌入={emb.backend}（只读），"
          f"LLM={rr['status']}（{rr['calls']} 次），只读护栏={'OK' if not diffs else 'FAIL'}，"
          f"耗时 {meta['elapsed_seconds']}s")
    for s in top[:10]:
        print(f"  {s['rank']:>2}. {s['name']:<22} 总分{s['total_score']:>6.2f}  "
              f"口味{s['taste_sim']:.2f} 性价比{s['value_score']:.2f}  "
              f"缺失项{len(s['missing_fields'])}")


def write_md(results, top, meta, p, rules, rr, llm_scores) -> None:
    ms = meta["missing_summary"]
    g = meta["readonly_guard"]
    L = [
        "# 个性化店铺口味匹配与打分结果（严格只读版）", "",
        f"运行时间：{meta['run_time']}　｜　口味细则：{p.get('profile_name')}　｜　"
        f"评分规则：{rules.get('rule_name')}", "",
        "## 一、口径与只读约束", "",
        "- 输入：`code/config/taste_profile.json`（用户口味细则）、"
        "`code/config/scoring_rules.json`（用户评分规则）、"
        "`data/processed/food_dataset.json`（已核实数据集）。",
        "- 向量嵌入：**只读加载** `output/taste_match_embedding.pkl`，仅 `encode()` 做 transform；"
        "未 `fit()`、未 `save()`、未写入任何 `.pkl`。",
        f"- 本地大模型：仅 `/api/chat` 推理调用（{rr['backend']}，{rr['calls']} 次，"
        f"status={rr['status']}）；未修改、更新、训练、微调模型，未写 `D:/OllamaModels` 下任何数据，"
        "未覆盖已落盘模型产出。",
        f"- 只读护栏：受保护路径 {len(g['protected'])} 项，运行前后快照"
        f"{'完全一致（unchanged=true）' if g['unchanged'] else '存在差异：' + str(g['differences'])}。",
        f"- 总分 = 100 × Σ(归一化权重 × 分项得分)；归一化权重 {meta['weights_normalized']}；"
        f"生效阈值 {meta['thresholds_effective']}。",
        "", "## 二、返回结果（按综合评分从高到低）", "",
        "| 排名 | 店铺名称 | 总分 | 口味匹配分 | 性价比分 | 人均价 | 缺失项 |",
        "|---:|---|---:|---:|---:|---:|---|",
    ]
    if not top:
        L.append("| — | **无符合口味且高性价比的店铺** | — | — | — | — | — |")
    for s in top:
        price = f"¥{s['avg_price']:.0f}" if s["avg_price"] is not None else "缺失"
        miss = "；".join(s["missing_fields"]) if s["missing_fields"] else "无"
        if s["price_is_unit"]:
            price += "（单品价）"
        L.append(f"| {s['board_rank']} | {s['name']} | {s['total_score']:.2f} | "
                 f"{s['taste_sim']:.4f}（{s['taste_match_score']:.2f}） | "
                 f"{s['value_score']:.4f}（{s['value_match_score']:.2f}） | {price} | {miss} |")
    L += ["", "### 榜单逐店说明", ""]
    for s in top:
        L += [f"#### 第 {s['board_rank']} 名. {s['name']}（{s['total_score']:.2f}，全量第 {s['rank']} 名）", "",
              f"- 总分计算式：`{total_formula(s, meta['weights_normalized'])}`",
              f"- 区域 / 品类 / 地址：{s['district'] or '未标注'} / {s['category'] or '未标注'} / "
              f"{s['address'] or '未标注'}",
              "- 关键匹配理由："]
        L += [f"  - [{x['type']}] {x['text']}" for x in s["key_match_reasons"]]
        L += ["- 主要扣分点："]
        L += [f"  - [{x['type']}] {x['text']}" for x in s["key_deductions"][:8]]
        L += [f"- 缺失项：{'；'.join(s['missing_fields']) if s['missing_fields'] else '无'}", ""]
    L += ["## 三、筛选过程与数据不足说明", "",
          f"- 数据集 {meta['total_records']} 条 → 硬过滤保留 {meta['kept_after_hard_filter']} 家"
          f"（剔除 {meta['dropped']} 家）→ 通过阈值 {meta['qualified_count']} 家 → 榜单 {meta['top_count']} 家。",
          f"- 剔除项：{json.dumps(meta['drop_reasons'], ensure_ascii=False) if meta['drop_reasons'] else '无'}。",
          f"- 阈值缺口 `threshold_shortfall`={meta['threshold_shortfall']}：榜单不足 topk 不回补未达标店铺。",
          f"- 有公开人均价 {meta['priced_records']}/{len(results)} 家；单品价口径 {meta['unit_price_records']} 家；"
          "价格缺失一律不猜值，性价比分按中性 0.45 处理并标注。",
          f"- 缺失项汇总：人均价 {ms['avg_price']}、无门牌级地址 {ms['address_no_doorplate']}、"
          f"区域未标注 {ms['district']}、口味描述 {ms['flavor']}、口味标签 {ms['taste_tags']}、"
          f"榜单荣誉 {ms['honors']}（分母 {len(results)} 家候选）。",
          f"- {meta['common_limit_note']}",
          "- 鱼类与甜食按用户评分规则处理：甜食由 `hard_filters.exclude_tags` 的「甜」标签硬过滤剔除（不推荐处理）；"
          "鱼类无专属标签，靠 `disliked_keywords` 逐条 −0.20 规则分并在 `taste_text` 中声明供本地大模型给低分"
          "（低分处理）。因此鱼类门店仍可能在榜单中出现但总分被压低，属规则既定口径，未擅自改为剔除。",
          "- 所有店铺、价格、口味信息均取自现有数据集，未编造；每条 `source_urls` 可回溯原始来源。",
          f"- 本轮只写入 {len(meta['files_written'])} 个新结果文件："
          + "、".join(f"`{Path(x).name}`" for x in meta["files_written"])
          + "；未修改、更新、训练、微调或写入任何模型数据及向量嵌入数据。",
          "", "## 四、本地大模型原始产出（原样）", "",
          "以下为本轮推理调用返回的分析数据，按模型返回顺序原样呈现；"
          "不改写、不润色、不优化、不美化、不补全、不重新组织。", "",
          "| 门店 id | score | reason |", "|---|---:|---|"]
    for sid, lj in llm_scores.items():
        L.append(f"| {sid} | {lj['score']} | {lj['reason']} |")
    L += ["", "## 五、可复现性", "",
          f"- 运行元数据与只读护栏结果见 `{OUT_JSON.name}` 的 `meta`；"
          f"自检项 `{json.dumps(meta['self_check'], ensure_ascii=False)}`。",
          "- 复现命令：`python code/personal_match.py`",
          "- 说明：`taste_sim` 为候选集内 min-max 相对量纲（原始余弦保留在 `taste_sim_raw`），"
          "换规则或换数据集后不可跨实验直接比绝对值；"
          "向量空间为既有嵌入对象的固定词表，新偏好文本中未登录的 n-gram 不参与，属只读复用限制。",
          ""]
    OUT_MD.write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    main()

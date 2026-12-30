# -*- coding: utf-8 -*-
"""
权重与筛选阈值可调性 / 可复现性验证
==================================
目的：证明「支持按我提供的规则调整权重和筛选阈值」，且调整只影响打分与筛选层，
不改动嵌入模型文件，也不改动任何本地大模型分析数据。

做法：复用主流程已落盘的「本地大模型原始输出」（逐条 llm_score_raw / llm_reason 原样读回），
只替换 scoring_rules.json 的 weights / thresholds 跑对照，因此各组模型产出完全一致，
差异 100% 来自用户提供的规则。写 output/_sensitivity/rules_V*.json 作为复现证据。

输出：output/规则敏感性验证.json、reports/规则敏感性验证.md
用法：python code/rule_sensitivity.py（需先跑过 code/taste_match.py）
"""
from __future__ import annotations

import json
from pathlib import Path

from common import CONFIG, DATA_PROCESSED, OUTPUT, REPORTS, load_json, save_json
from taste_match import run

PROFILE = CONFIG / "taste_profile.json"
RULES = CONFIG / "scoring_rules.json"
DATA = DATA_PROCESSED / "food_dataset.json"
EXP = OUTPUT / "_sensitivity"


def spearman(a: list[str], b: list[str]) -> float:
    common = [x for x in a if x in b]
    if len(common) < 2:
        return 0.0
    ra = {x: i for i, x in enumerate(a)}
    rb = {x: i for i, x in enumerate(b)}
    n = len(common)
    d2 = sum((ra[x] - rb[x]) ** 2 for x in common)
    return round(1.0 - 6.0 * d2 / (n * (n * n - 1)), 4)


def main():
    main_obj = load_json(OUTPUT / "taste_match_result.json")
    meta = load_json(OUTPUT / "taste_match_meta.json")
    if not main_obj or not meta:
        raise RuntimeError("请先运行 python code/taste_match.py")
    # 原样读回本轮本地大模型分析数据：数值与措辞一字不改
    llm_scores = {}
    for s in main_obj["results"]:
        if s.get("llm_score_raw") is not None:
            llm_scores[s["id"]] = {"score": s["llm_score_raw"],
                                   "reason": s["llm_reason"]}
    rr = {"scores": llm_scores, "backend": meta["llm_backend"],
          "calls": meta["llm_calls"], "seconds": meta["llm_seconds"],
          "status": meta["llm_status"]}
    base = load_json(RULES)
    EXP.mkdir(parents=True, exist_ok=True)

    variants = [
        ("V0_基线", {}, {}),
        ("V1_性价比权重优先",
         {"weights": {"taste_sim": 0.20, "value_score": 0.50, "rule_score": 0.10, "llm_score": 0.20}}, {}),
        ("V2_筛选阈值收紧", {},
         {"thresholds": {"min_taste_sim": 0.45, "min_value_score": 0.60,
                         "high_value_label": 0.55, "high_taste_label": 0.35}}),
        ("V3_权重与阈值同时调整",
         {"weights": {"taste_sim": 0.25, "value_score": 0.45, "rule_score": 0.10, "llm_score": 0.20}},
         {"thresholds": {"min_taste_sim": 0.40, "min_value_score": 0.55,
                         "high_value_label": 0.55, "high_taste_label": 0.35}}),
    ]

    groups = []
    for name, wpatch, tpatch in variants:
        r = json.loads(json.dumps(base, ensure_ascii=False))
        r["rule_name"] = name
        if wpatch:
            r.update(wpatch)
        if tpatch:
            r.update(tpatch)
        rp = EXP / f"rules_{name}.json"
        save_json(r, rp)
        out = run(PROFILE, rp, DATA, write_output=False, rerank_result=rr)
        m, top = out["meta"], out["top"]
        groups.append({
            "name": name, "rules_file": str(rp),
            "weights": m["weights_normalized"], "thresholds_effective": m["thresholds_effective"],
            "topk": m["topk"], "qualified_count": m["qualified_count"],
            "top_count": m["top_count"], "threshold_relaxed": m["threshold_relaxed"],
            "top_ids": [s["id"] for s in top],
            "top_names": [s["name"] for s in top],
            "top_total_scores": [s["total_score"] for s in top],
            "embed_backend": m["embed_backend"], "llm_status": m["llm_status"],
            "llm_scored_records": m["llm_scored_records"],
        })

    b = groups[0]["top_ids"]
    for g in groups:
        inter = len(set(b) & set(g["top_ids"]))
        g["jaccard_vs_baseline"] = round(inter / len(set(b) | set(g["top_ids"])), 4) if (set(b) | set(g["top_ids"])) else 0.0
        g["spearman_vs_baseline"] = spearman(b, g["top_ids"])

    same_embed = len({g["embed_backend"] for g in groups}) == 1
    same_llm = len({g["llm_scored_records"] for g in groups}) == 1
    report = {
        "purpose": "验证权重与筛选阈值按用户规则可调，且模型分析数据与嵌入模型保持不变",
        "assumption": "既定前提：会调用本地大模型；本验证复用主流程原样落盘的模型输出，不改写、不润色、不重新组织",
        "reused_llm_records": len(llm_scores),
        "same_embed_backend": same_embed, "same_llm_scored_records": same_llm,
        "groups": groups,
    }
    save_json(report, OUTPUT / "规则敏感性验证.json")

    L = ["# 权重与筛选阈值可调性验证", "",
         "- 目的：证明打分流程支持按用户提供的规则调整权重与筛选阈值，且调整只作用于打分/筛选层。",
         "- 既定前提：会调用本地大模型。本验证复用主流程原样落盘的模型分析数据"
         f"（{len(llm_scores)} 条，score 与 reason 一字不改），因此各组模型产出完全一致。",
         f"- 各组嵌入后端一致：{same_embed}；各组获得模型重排分的记录数一致：{same_llm}。",
         "- 各组的规则文件已落在 `output/_sensitivity/rules_V*.json`，可逐条复核。", "",
         "| 组 | 归一化权重 | 生效阈值(min口味/min性价比) | 通过阈值数 | 榜单数 | Jaccard | Spearman |",
         "|---|---|---|---:|---:|---:|---:|"]
    for g in groups:
        w = json.dumps(g["weights"], ensure_ascii=False)
        t = g["thresholds_effective"]
        L.append(f"| {g['name']} | `{w}` | {t.get('min_taste_sim')} / {t.get('min_value_score')} | "
                 f"{g['qualified_count']} | {g['top_count']} | {g['jaccard_vs_baseline']} | "
                 f"{g['spearman_vs_baseline']} |")
    L += ["", "## 各组榜单（按总分降序）", ""]
    for g in groups:
        L += [f"### {g['name']}", ""]
        L += [f"{i + 1}. {n}（{s:.2f}）" for i, (n, s) in enumerate(
            zip(g["top_names"], g["top_total_scores"]))]
        L.append("")
    L += ["## 结论", "",
          "- 权重与阈值均由 `scoring_rules.json` 提供，替换文件或改字段即可调整，无需改代码。",
          "- 阈值真正参与筛选：`qualified_count` 与 `top_count` 随阈值变化；"
          "榜单只从通过阈值的店铺按总分排序产生，通过数不足 topk 时不补足（`threshold_relaxed`）。",
          "- 口味偏好里的 `require_high_value` 会把 `high_value_label` 升级为硬门槛，"
          "生效后的阈值记录在 `thresholds_effective`，原始阈值在 `thresholds_raw`。",
          "- 调整规则不改变向量嵌入后端，也不改变本地大模型原始输出。", ""]
    (REPORTS / "规则敏感性验证.md").write_text("\n".join(L), encoding="utf-8")
    print("[rule_sensitivity] 完成：", "; ".join(
        f"{g['name']} 通过{g['qualified_count']} 榜单{g['top_count']} Jaccard={g['jaccard_vs_baseline']}"
        for g in groups))
    print(f"  嵌入后端一致={same_embed} 模型数据一致={same_llm} 复用模型输出 {len(llm_scores)} 条")


if __name__ == "__main__":
    main()

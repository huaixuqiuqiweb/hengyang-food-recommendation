# -*- coding: utf-8 -*-
"""
交付自检（主理人 Phase 4 汇编前）
================================
核对全部交付物是否存在、可解析、字段齐全、无个人信息残留、地图合规。
输出 reports/交付自检.json；发现阻断性问题时返回非零退出码。
用法：python code/verify_delivery.py
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

from common import DATA_PROCESSED, DATA_RAW, OUTPUT, REPORTS, ROOT, load_json, now_str

PII_PATTERNS = {
    "11位手机号": re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)"),
    "座机号": re.compile(r"(?<!\d)0734[- ]?\d{7,8}(?!\d)"),
    "邮箱": re.compile(r"[\w.\-]+@[\w.\-]+\.\w+"),
}
REQUIRED_FIELDS = ["id", "name", "address", "district", "avg_price", "flavor",
                   "taste_tags", "background", "category", "source_urls",
                   "confidence", "desensitized"]


def main():
    checks, blockers = [], []

    def ck(name, cond, detail=""):
        checks.append({"check": name, "pass": bool(cond), "detail": str(detail)[:300]})
        if not cond:
            blockers.append(name)

    man = load_json(DATA_RAW / "manifest.json", []) or []
    ck("来源清单存在且 22 项", len(man) == 22, f"{len(man)} 项")
    ck("来源清单含合规标记", all("compliance" in m for m in man))
    raw_md = list(DATA_RAW.glob("src_*.md"))
    ck("原始资料 22 篇", len(raw_md) == 22, f"{len(raw_md)} 篇")

    ds_path = DATA_PROCESSED / "food_dataset.json"
    ds = load_json(ds_path, {}) or {}
    recs = ds.get("records", [])
    ck("结构化数据集存在", bool(ds))
    ck("记录数 >= 18 且与 meta.record_count 一致",
       len(recs) >= 18 and len(recs) == ds.get("meta", {}).get("record_count"),
       f"{len(recs)} 条 / meta {ds.get('meta', {}).get('record_count')}")
    ck("点位区域均已标注（有确定位置）",
       all((r.get("district") or "").strip() for r in recs),
       f"未标注 {sum(1 for r in recs if not (r.get('district') or '').strip())} 条")
    ids = [r.get("id") for r in recs]
    ck("id 唯一", len(set(ids)) == len(ids))
    missing = {f: sum(1 for r in recs if f not in r) for f in REQUIRED_FIELDS}
    ck("必需字段齐全", all(v == 0 for v in missing.values()), str(missing))
    bad_price = [r.get("id") for r in recs
                 if r.get("avg_price") is not None and not isinstance(r["avg_price"], (int, float))]
    ck("avg_price 为数值或 null", not bad_price, str(bad_price[:8]))
    bad_src = [r.get("id") for r in recs if not isinstance(r.get("source_urls"), list)]
    ck("source_urls 为列表", not bad_src, str(bad_src[:8]))
    known = {m.get("url") for m in man}
    orphan = [u for r in recs for u in (r.get("source_urls") or []) if u not in known]
    ck("来源 URL 可追溯到 manifest", not orphan, str(orphan[:5]))

    blob = ds_path.read_text(encoding="utf-8") if ds_path.exists() else ""
    for name, pat in PII_PATTERNS.items():
        hit = pat.findall(blob)
        ck(f"数据集中无{name}", not hit, str(hit[:3]))
    ck("脱敏标记存在", "[已脱敏]" not in blob or "desensitized" in blob)

    q = load_json(DATA_PROCESSED / "quality_report.json", {}) or {}
    ck("质检报告存在", bool(q))
    for p in [DATA_PROCESSED / "food_dataset.csv", DATA_PROCESSED / "food_dataset.md"]:
        ck(f"产出 {p.name}", p.exists())

    mr = load_json(OUTPUT / "match_result.json", {}) or {}
    ck("匹配打分结果存在", bool(mr.get("results")))
    meta = mr.get("meta", {})
    ck("记录了降级/后端信息", "llm_status" in meta and "embed_backend" in meta,
       f"llm={meta.get('llm_status')}, embed={meta.get('embed_backend')}")
    html_p = OUTPUT / "美食地图.html"
    if html_p.exists():
        h = html_p.read_text(encoding="utf-8")
        ck("地图使用腾讯地图 GL JS", "map.qq.com/api/gljs" in h)
        ck("地图密钥代理占位符保留", "__WB_HTTP_PORT__" in h and "__WB_TMAP_SECRET__" in h)
        ck("地图前端无 key 参数", "key=" not in h)
        ck("地图含点位与路线", "TMap.MultiMarker" in h and "TMap.MultiPolyline" in h)
    else:
        ck("地图文件存在", False)
    ck("风味分布图存在", (OUTPUT / "风味分布图.png").exists())

    # 本轮交付：个性化店铺口味匹配与打分流程
    tm = load_json(OUTPUT / "taste_match_result.json", {}) or {}
    tres = tm.get("results", [])
    tmeta = tm.get("meta", {})
    ck("本轮打分结果存在", bool(tres), f"{len(tres)} 条")
    REQUIRED_TM = ["name", "total_score", "taste_sim", "value_score",
                   "key_match_reasons", "key_deductions", "rule_basis"]
    ck("7 项必含字段齐全", all(all(f in s for f in REQUIRED_TM) for s in tres))
    ck("关键理由/扣分点/规则依据非空",
       all(s.get("key_match_reasons") and s.get("key_deductions") and s.get("rule_basis")
           for s in tres))
    ck("本轮调用本地大模型", tmeta.get("llm_status") == "ok",
       f"llm={tmeta.get('llm_status')}, calls={tmeta.get('llm_calls')}")
    ck("本轮记录生效阈值与权重", "thresholds_effective" in tmeta and "weights_normalized" in tmeta)
    ck("阈值真正参与筛选", all("qualified" in s and "failed_gates" in s for s in tres))
    ck("榜单按总分降序", all(a["total_score"] >= b["total_score"]
                             for a, b in zip(tm.get("top", []), tm.get("top", [])[1:])))
    ck("本轮嵌入模型已持久化", (OUTPUT / "taste_match_embedding.pkl").exists())
    tmm = load_json(OUTPUT / "taste_match_meta.json", {}) or {}
    ck("本轮复现元数据存在", bool(tmm))
    ck("扣分损失闭环 / 模型原样 / 榜单合格三项自检通过",
       all(tmm.get("self_check", {}).get(k) for k in
           ("deduction_identity", "llm_output_verbatim", "top_all_qualified")),
       str(tmm.get("self_check")))
    ck("关键匹配理由不含模型理由原文",
       all(s.get("llm_reason") is None or
           all(s["llm_reason"] not in x.get("text", "") for x in s["key_match_reasons"])
           for s in tres))
    for p in ["taste_match_result.csv", "taste_match_result.md"]:
        ck(f"产出 {p}", (OUTPUT / p).exists())
    md = (OUTPUT / "taste_match_result.md").read_text(encoding="utf-8") if (OUTPUT / "taste_match_result.md").exists() else ""
    ck("报告含模型原始输出（原样）小节", "本地大模型原始输出（原样）" in md)
    sens = load_json(OUTPUT / "规则敏感性验证.json", {}) or {}
    ck("规则敏感性验证存在且模型数据未变",
       bool(sens.get("groups")) and sens.get("same_embed_backend") and sens.get("same_llm_scored_records"))
    ck("敏感性验证规则文件齐备", len(list((OUTPUT / "_sensitivity").glob("rules_V*.json"))) == 4
       if (OUTPUT / "_sensitivity").exists() else False)
    for p in ["对照实验报告.md", "美食文化介绍.md", "参考文献.md", "流程与合规说明.md",
              "口味匹配打分流程说明.md", "规则敏感性验证.md"]:
        ck(f"报告 {p}", (REPORTS / p).exists())

    out = {"time": now_str(), "passed": len(checks) - len(blockers),
           "total": len(checks), "blockers": blockers, "checks": checks}
    (REPORTS / "交付自检.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[verify] {out['passed']}/{out['total']} 通过")
    if blockers:
        print("[verify] 阻断项：" + "、".join(blockers))
    else:
        print("[verify] 全部交付物就绪")
    return 1 if blockers else 0


if __name__ == "__main__":
    sys.exit(main())

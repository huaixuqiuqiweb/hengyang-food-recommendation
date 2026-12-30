# -*- coding: utf-8 -*-
"""
参考文献与来源清单生成
======================
从 data/raw/manifest.json 与数据集 source_urls 汇总全部采集来源，
并附方法/合规依据文献，输出 reports/参考文献.md。
用法：python code/references.py
"""
from __future__ import annotations

import json
from pathlib import Path
from urllib.parse import urlparse

from common import DATA_PROCESSED, DATA_RAW, REPORTS, load_json, now_str

METHOD_REFS = [
    ("方法与模型", "G. Salton, M. J. McGill. Introduction to Modern Information Retrieval. McGraw-Hill, 1983.", "TF-IDF 权重与向量空间模型原始出处"),
    ("方法与模型", "S. Deerwester et al. Indexing by Latent Semantic Analysis. Journal of the American Society for Information Science, 1990.", "截断 SVD 稠密向量（LSA）原始出处"),
    ("方法与模型", "Y. Koren, R. Bell, C. Volinsky. Matrix Factorization Techniques for Recommender Systems. IEEE Computer, 2009.", "推荐系统打分/隐向量建模依据"),
    ("方法与模型", "T. Mikolov et al. Efficient Estimation of Word Representations in Vector Space. ICLR Workshop, 2013.", "词嵌入思想参照"),
    ("方法与模型", "N. Reimers, I. Gurevych. Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks. EMNLP-IJCNLP, 2019.", "句向量余弦匹配参照"),
    ("工具与平台", "Ollama 官方文档与 API 参考（/api/chat, /api/embed, /api/tags）: https://github.com/ollama/ollama", "本地开源大模型服务，实测 0.40.26"),
    ("工具与平台", "Qwen 团队. Qwen3.5 模型卡与 Ollama 模型库 qwen3.5:9b: https://ollama.com/library/qwen3.5", "本地部署模型，Q4_K_M，含 vision 能力"),
    ("工具与平台", "scikit-learn 开发者文档: TfidfVectorizer / TruncatedSVD / normalize", "本地嵌入实现依赖"),
    ("工具与平台", "腾讯位置服务 WebGL JS API 文档: https://lbs.qq.com/webApi/javascriptGL/glGuide/glOverview", "地图底图与 GCJ-02 坐标系依据"),
    ("工具与平台", "密钥代理配置说明: https://lbs.qq.com/webApi/javascriptGL/glGuide/glKeyDelegate", "默认场景前端不暴露 key"),
    ("行业榜单", "米其林指南 湖南省 2027（首版湖南榜单发布信息），衡阳市商务局转载", "门店交叉核验来源"),
    ("行业榜单", "大众点评 2024 必吃榜入围名单（衡阳 9 家），衡阳市政府网转载", "人均价格与门店交叉核验来源"),
    ("合规依据", "《中华人民共和国个人信息保护法》（2021）", "个人信息零采集与脱敏依据"),
    ("合规依据", "《中华人民共和国数据安全法》（2021）、《中华人民共和国网络安全法》（2017）", "数据处理与爬虫行为边界依据"),
    ("合规依据", "GB/T 7714 信息与文献 参考文献著录规则", "文献著录格式参照"),
]


def main():
    man = load_json(DATA_RAW / "manifest.json", []) or []
    ds = load_json(DATA_PROCESSED / "food_dataset.json", {}) or {}
    recs = ds.get("records", [])
    urls = {}
    for m in man:
        u = m.get("url", "")
        if u:
            urls[u] = {"title": m.get("title", ""), "date": m.get("publish_date"),
                       "fetch_time": m.get("fetch_time"), "channel": m.get("channel"),
                       "compliance": m.get("compliance"), "quality": m.get("quality")}
    for r in recs:
        for u in r.get("source_urls", []) or []:
            urls.setdefault(u, {"title": "", "date": None, "fetch_time": None,
                                "channel": "数据集引用", "compliance": None, "quality": None})

    L = ["# 参考文献与来源清单", "",
         f"- 汇编时间：{now_str()}　｜　网页来源 {len(urls)} 条　｜　方法/合规依据 {len(METHOD_REFS)} 条",
         "- 说明：网页来源均为公开可自由访问页面，仅作研究性引用与事实核验；"
         "所有门店数据均已脱敏，不含个人信息。", "",
         "## 一、网页采集来源（按域名分组）", ""]
    by_host: dict[str, list] = {}
    for u, info in urls.items():
        h = urlparse(u).netloc or "未知来源"
        by_host.setdefault(h, []).append((u, info))
    idx = 1
    for h, items in sorted(by_host.items()):
        L.append(f"### {h}（{len(items)} 条）")
        L.append("")
        for u, info in items:
            t = info.get("title") or "（标题未获取）"
            d = info.get("date") or "发布日期未标注"
            ft = info.get("fetch_time") or "—"
            cp = info.get("compliance") or "未标注"
            L.append(f"[{idx}] {t}. {d}. 抓取于 {ft}. 合规标记：{cp}. <{u}>")
            idx += 1
        L.append("")
    L += ["## 二、方法、工具与合规依据", "",
          "| 类别 | 文献 / 资料 | 用途 |", "|---|---|---|"]
    for c, ref, use in METHOD_REFS:
        L.append(f"| {c} | {ref} | {use} |")
    L += ["", "## 三、引用与复用约定", "",
          "1. 门店名称、价格、地址、口味与风土背景均来自上表公开来源，交叉核验记录见 "
          "`data/processed/quality_report.json`。",
          "2. 引用时请保留原始 URL 与抓取时间；本报告不转载原文全文，仅保留事实性摘录用于核验。",
          "3. 地图点位为行政区级近似坐标（GCJ-02），非门牌精确定位；底图服务为腾讯地图，"
          "未使用境外地图服务或第三方瓦片。", ""]
    (REPORTS / "参考文献.md").write_text("\n".join(L), encoding="utf-8")
    print(f"[refs] 完成：{len(urls)} 条网页来源 + {len(METHOD_REFS)} 条依据 -> reports/参考文献.md")


if __name__ == "__main__":
    main()

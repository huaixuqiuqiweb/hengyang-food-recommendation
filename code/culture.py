# -*- coding: utf-8 -*-
"""
多模态美食文化介绍生成（点位 / 区域对应版）
==========================================
1) 用 matplotlib 本地绘制「风味—价格分布图」PNG（不依赖外部图像服务），数据取自
   output/personal_match_result.json（当前工作区最新的个性化口味匹配打分结果）
2) 将该图以 base64 传给本地 Qwen3.5 9B 的 vision 通道，让模型读图；再以纯文本调用
   模型，依据「新打分结果点位 + 结构化数据集 + 核实整理报告」撰写按点位/区域组织的
   美食文化介绍（真正调用本地开源多模态大模型）
3) 输出 reports/美食文化介绍.md、output/风味分布图.png、output/culture_meta.json

红线：模型输出原样保留，不改写、不润色、不优化、不美化、不补全、不重新组织；
      介绍中的地方特色、代表菜品与文化背景均取自已核实资料，未提供的明确标注，不编造。
      若 vision 通道不可用，降级为纯文本生成并在报告中标注，不伪造模型结论。
用法：python code/culture.py
"""
from __future__ import annotations

import base64
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import DATA_PROCESSED, OUTPUT, REPORTS, LocalLLM, load_json, now_str, save_json

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

PM = OUTPUT / "personal_match_result.json"
DS = DATA_PROCESSED / "food_dataset.json"
REPORT = REPORTS / "衡阳美食信息核实整理.md"


def draw_chart(recs: list[dict], scored: list[dict]) -> Path:
    """沿用原有图表风格（两子图、暖色系），数据换为当前新数据。"""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.4))
    fig.patch.set_facecolor("#fffdf9")

    # 左：品类分布（当前数据集 53 条门店）
    cats: dict[str, int] = {}
    for r in recs:
        c = (r.get("category") or "其他").strip() or "其他"
        cats[c] = cats.get(c, 0) + 1
    items = sorted(cats.items(), key=lambda x: -x[1])[:10]
    ax = axes[0]
    ax.set_facecolor("#fffdf9")
    bars = ax.barh([k for k, _ in items][::-1], [v for _, v in items][::-1],
                   color="#c9552f", alpha=.85, height=.62)
    for b, v in zip(bars, [v for _, v in items][::-1]):
        ax.text(v + .08, b.get_y() + b.get_height() / 2, str(v), va="center", fontsize=10)
    ax.set_title("门店品类分布（条）", fontsize=14, color="#8c2f1d", fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=10)

    # 右：人均价格 vs 匹配总分（当前打分结果 46 条候选）
    ax = axes[1]
    ax.set_facecolor("#fffdf9")
    xs = [s["avg_price"] for s in scored if s.get("avg_price") is not None]
    ys = [s["total_score"] for s in scored if s.get("avg_price") is not None]
    cols = ["#c0392b" if s.get("qualified") else "#d9a066"
            for s in scored if s.get("avg_price") is not None]
    ax.scatter(xs, ys, c=cols, s=52, alpha=.8, edgecolors="white", linewidths=.8)
    top_names = {s["name"] for s in scored if s.get("board_rank")}
    for s in scored:
        if s.get("avg_price") is not None and s["name"] in top_names:
            ax.annotate(s["name"], (s["avg_price"], s["total_score"]),
                        fontsize=8.5, xytext=(4, 4), textcoords="offset points", color="#7a3b1d")
    ax.set_xlabel("人均价格（元）", fontsize=11)
    ax.set_ylabel("匹配总分", fontsize=11)
    ax.set_title("性价比—匹配得分分布（红=通过阈值）", fontsize=14, color="#8c2f1d", fontweight="bold")
    ax.grid(alpha=.25, linestyle="--")
    ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("衡阳特产与特色美食门店 · 数据概览（当前口径）", fontsize=16,
                 color="#8c2f1d", fontweight="bold", y=.99)
    fig.tight_layout(rect=[0, 0, 1, .95])
    p = OUTPUT / "风味分布图.png"
    fig.savefig(p, dpi=120, facecolor=fig.get_facecolor())
    plt.close(fig)
    return p


def report_area_rows(text: str) -> dict[str, list[tuple[str, str, str]]]:
    """从核实整理报告中按区域章节抽取（类别｜已核实信息｜来源）表格行，仅作资料索引。"""
    out: dict[str, list[tuple[str, str, str]]] = {}
    for m in re.finditer(r"^## (\d+)\. (.+)$", text, re.M):
        name = m.group(2).strip()
        seg = text[m.end():]
        nxt = re.search(r"^---\s*$", seg, re.M)
        if nxt:
            seg = seg[:nxt.start()]
        rows = []
        for line in seg.splitlines():
            if line.startswith("| ") and not line.startswith("|---") and not line.startswith("| 类别"):
                cells = [c.strip() for c in line.strip().strip("|").split("|")]
                if len(cells) >= 3:
                    rows.append((cells[0], cells[1], cells[2]))
        out[name] = rows
    return out


def build_context(top: list[dict], recs: list[dict], sp: list[dict],
                  areas: dict[str, list[tuple[str, str, str]]]) -> str:
    """资料摘要：点位 → 代表菜品/特产 → 区域已核实事实，全部来自工作区现有文件。"""
    lines = [
        f"【一、地图点位与游览路线】共 {len(top)} 个点位，顺序＝综合评分从高到低；"
        f"起点 {top[0]['name']}，终点 {top[-1]['name']}。",
    ]
    for i, s in enumerate(top):
        lines.append(
            f"- {i+1}. {s['name']}｜区域 {s.get('district') or '未标注'}｜品类 {s.get('category','')}"
            f"｜人均 {s.get('avg_price') if s.get('avg_price') is not None else '未获取'}"
            f"｜口味 {str(s.get('flavor',''))[:60]}｜风土 {str(s.get('background',''))[:110]}")
    lines.append("")
    lines.append("【二、区域已核实事实（核实整理报告，含来源编号）】")
    for area in ["蒸湘区", "雁峰区", "石鼓区", "珠晖区", "南岳区", "衡阳县"]:
        rows = areas.get(area, [])
        if not rows:
            continue
        lines.append(f"◆ {area}")
        for cat, info, src in rows[:10]:
            lines.append(f"  · {cat}：{info[:130]} {src}")
    lines.append("")
    lines.append("【三、地方特产 / 代表菜品 / 非遗（结构化数据集 specialties）】")
    for s in sp:
        desc = s.get("description") or s.get("background") or s.get("content") or ""
        lines.append(f"- {s.get('name','')}（{s.get('type') or s.get('category','')}）：{str(desc)[:130]}")
    lines.append("")
    lines.append("【四、风土背景线索（结构化数据集 records）】")
    for r in recs[:32]:
        b = str(r.get("background", "")).strip()
        if b:
            lines.append(f"- {r.get('name','')}｜{r.get('district','') or '区域未标注'}：{b[:130]}")
    return "\n".join(lines)


CULTURE_PROMPT = """你是湖南衡阳地方饮食文化研究者。请依据下面的【已核实资料摘要】，撰写一篇面向普通游客的
《衡阳美食文化介绍》，按「点位 / 区域」组织，要求：
1) 以资料中出现的区域（如蒸湘区、雁峰区、石鼓区、珠晖区、南岳区、衡阳县、市级全域）为线索分段；
   每段写清该区域的地方特色、代表菜品与文化背景，尽量呼应资料中给出的地图点位与游览路线顺序。
2) 只能使用资料摘要中出现的具体品类、工艺、菜品、地名、店名与历史线索；不得添加资料中没有的
   店名、菜品、史实、地名，不得打分、评级或给出主观分值，不得编造未提供信息。
3) 结尾给一段 80 字以内的「寻味建议」，可参照资料给出的起点到终点顺序安排早餐、正餐、夜宵时段。
4) 全文用简体中文，平实克制，不用夸张宣传语，不用破折号堆砌，不写 Markdown 表格。

【已核实资料摘要】
{context}
"""


def vision_chat(base_url: str, model: str, b64: str, prompt: str,
                num_predict: int = 220, timeout: int = 240) -> str:
    """单次视觉调用：图片经 Ollama images 字段送入 qwen3.5 的视觉投影器。

    本机模型 num_ctx=4096，故读图与长文本生成分两次调用，避免图片 token +
    长提示词超出上下文导致 HTTP 400。
    """
    import urllib.request
    payload = {
        "model": model, "stream": False, "think": False,
        "messages": [{"role": "user", "content": prompt, "images": [b64]}],
        "options": {"num_predict": num_predict, "temperature": 0.3},
    }
    req = urllib.request.Request(f"{base_url}/api/chat",
                                 data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        r = json.loads(resp.read().decode("utf-8"))
    return r.get("message", {}).get("content", "").strip()


def point_index_md(top: list[dict], ds_recs: list[dict],
                   areas: dict[str, list[tuple[str, str, str]]]) -> list[str]:
    """附：点位与区域对应的美食文化索引（已核实事实，逐项标来源，缺失明确标注）。"""
    rec_by_id = {r["id"]: r for r in ds_recs}
    L = ["## 附：点位与区域对应的美食文化索引（已核实事实）", "",
         "> 本附录只摘录现有文件字段；地方特色、代表菜品、文化背景均标注出处，未提供的标为「未提供」，不做推断。", ""]
    for i, s in enumerate(top):
        r = rec_by_id.get(s["id"], {})
        src = r.get("source_urls") or s.get("source_urls") or []
        L += [f"### {i+1}. {s['name']}（区域：{s.get('district') or '未标注'}）", "",
              f"- 地方特色 / 口味：{str(s.get('flavor') or '未提供')[:160]}",
              f"- 代表菜品 / 品类：{s.get('category') or '未提供'}"
              f"；数据集 specialty 字段：{str(r.get('specialty') or '未提供')[:120]}",
              f"- 文化背景：{str(s.get('background') or '未提供')[:220]}",
              f"- 来源：数据集 `{s['id']}` 的 source_urls（{len(src)} 条）"
              f"{'；' + '、'.join(str(x) for x in src[:2]) if src else '（该条未给出可核对链接）'}", ""]
    L += ["### 区域层：地方特色 / 代表菜品（核实整理报告表格行，含来源编号）", ""]
    for area in ["蒸湘区", "雁峰区", "石鼓区", "珠晖区", "南岳区", "衡阳县"]:
        rows = areas.get(area, [])
        if not rows:
            L.append(f"- **{area}**：核实整理报告本章未写入条目（见 0.2 节口径）。")
            continue
        picks = [x for x in rows if any(k in x[0] for k in
                 ["特色", "非遗", "名菜", "糕点", "街区", "斋席", "菜谱", "地理标志", "特产", "顺口溜", "县域"])]
        for cat, info, src in (picks[:5] or rows[:3]):
            L.append(f"- **{area}**｜{cat}：{info[:200]} {src}")
    L += ["", "> 与点位/区域对应的完整美食文化介绍见上文「二、美食文化介绍（模型原样输出）」；",
          "> 模型输出按模型返回原样呈现，未改写、未润色、未优化、未美化、未补全、未重新组织。"]
    return L


def main():
    ds = load_json(DS, {}) or {}
    recs = ds.get("records", [])
    sp = ds.get("specialties", [])
    pm = load_json(PM, {}) or {}
    scored = pm.get("results", [])
    top = pm.get("top", [])
    if not recs or not top or not scored:
        raise RuntimeError("缺少当前数据集或打分结果，请先完成 Phase 3 与 python code/personal_match.py")
    report_text = REPORT.read_text(encoding="utf-8") if REPORT.exists() else ""
    areas = report_area_rows(report_text)

    png = draw_chart(recs, scored)
    context = build_context(top, recs, sp, areas)

    llm = LocalLLM(enabled=True)
    vision_status, chart_desc = "unavailable", None
    if llm.available():
        b64 = base64.b64encode(png.read_bytes()).decode("ascii")
        try:
            chart_desc = vision_chat(
                llm.base_url, llm.model, b64,
                "用 3 句话描述你在这张图里看到的门店品类分布与价格—得分关系，"
                "并指出高分段门店大致的人均价格区间。")
            vision_status = "ok" if chart_desc else "failed"
        except Exception as e:
            print(f"[culture] vision 通道失败，降级为纯文本：{type(e).__name__}: {str(e)[:180]}")

    # 本机 num_ctx=4096；资料摘要按点位/区域优先排序后截断，留出足够的生成空间
    prompt = CULTURE_PROMPT.format(context=context[:2600])
    if chart_desc:
        prompt = ("【本地 Qwen3.5 视觉通道读图结果，供参考】\n" + chart_desc +
                  "\n\n" + prompt)
    intro = llm.chat(prompt, num_predict=1400, temperature=0.5)
    if not intro:
        vision_status = "unavailable"

    L = ["# 衡阳美食文化介绍", "",
         f"> 生成时间：{now_str()}　｜　多模态通道：`{llm.backend}`（vision={vision_status}）",
         f"> 配图：`output/风味分布图.png`（本地绘制，作为图像输入送入本地开源大模型）",
         f"> 点位与区域资料：`output/personal_match_result.json`（Top {len(top)}）、"
         f"`data/processed/food_dataset.json`（{len(recs)} 家门店 / {len(sp)} 条特产）、"
         "`reports/衡阳美食信息核实整理.md`。",
         "> 模型输出均原样保留，未润色、未改写、未二次加工；若模型返回末尾不完整，亦不补全。", "",
         "## 一、模型读图结果（原样）", "",
         chart_desc or "（视觉通道不可用，本次未产生读图结果）", "",
         "## 二、美食文化介绍（模型原样输出）", "",
         intro or "（本地模型不可用，未生成正文；可启动 Ollama 后重跑 python code/culture.py）",
         "", "---", ""]
    L += point_index_md(top, recs, areas)
    (REPORTS / "美食文化介绍.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    save_json({"vision_status": vision_status, "backend": llm.backend,
               "chart": str(png), "vision_desc_chars": len(chart_desc or ""),
               "intro_chars": len(intro or ""), "point_count": len(top),
               "area_count": len([a for a in ["蒸湘区", "雁峰区", "石鼓区", "珠晖区", "南岳区", "衡阳县"]
                                  if areas.get(a)]),
               "source": str(PM), "time": now_str()},
              OUTPUT / "culture_meta.json")
    print(f"[culture] 完成：vision={vision_status}，点位 {len(top)}，区域 {len(areas)} -> reports/美食文化介绍.md, {png.name}")
    return vision_status


if __name__ == "__main__":
    main()

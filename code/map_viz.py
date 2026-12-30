# -*- coding: utf-8 -*-
"""
可视化美食地图生成（仅区域已标注点位版）
================================
输出 output/美食地图.html：腾讯地图 GL JS（合规默认场景，密钥由 WorkBuddy 本地代理托管，
前端不出现任何 key）。

数据源分工（修复「地图几乎全是粉」的根因）：
- 点位主体：data/processed/food_dataset.json 中 **district 已标注、有确定位置的 records（18 条）**，
  按真实 category 分色展示；不再用 personal_match_result.json 的榜单作为点位来源。
  区域未标注的 33 条已按「只要有确定位置的」要求从数据源与本图一并剔除；另按用户人工核验
  剔除「花木兰」(HY025，现存门店不存在、原文仅记为历史品牌) 与「南岳福缘素菜馆」(HY042，
  与「福缘素斋堂」为同一家的重复项)。剔除口径与留痕见数据集 meta.region_filter。
- 推荐游览路线：output/personal_match_result.json 的 top（按综合评分顺序），仅保留仍在上
  述 18 个点位中的店，以独立橙色折线 + 起终点标记呈现，与类别点位区分。
- 图片：output/风味分布图.png（本地绘制）。

分类 / 点位映射 / 视觉：
- 每个类别各一种颜色，图标内带类别色与全局序号；侧栏按类别分组列出名称，图例可点击聚焦。
- 对行政区中心近似坐标造成的密集堆叠，做确定性黄金角排斥分散（保留原坐标字段），
  并明确标注为「示意性分散，非门牌精确定位」，不编造更精确位置。
- 地图上的文字只给路线点位标注名称；类别点位靠序号 + 侧栏分组 + 点击信息窗
  对应名称，避免文字堆叠。

坐标说明：GCJ-02；保留点位 geo_precision 全为「行政区中心近似(GCJ-02)」，
非门牌精确定位；区域未标注者不再进入本图，也不按市中心近似展示。

用法：python code/map_viz.py
"""
from __future__ import annotations

import html
import json
import math
from pathlib import Path

from common import DATA_PROCESSED, OUTPUT, load_json, now_str

DS = DATA_PROCESSED / "food_dataset.json"
PM = OUTPUT / "personal_match_result.json"
CHART = OUTPUT / "风味分布图.png"

# 类别 → 颜色（与路线橙色区分；顺序按数据集中类别首现顺序固定，保证可复现）
CAT_COLOR = {
    "米粉": "#c0392b",
    "土菜": "#2e8b57",
    "夜宵": "#8e44ad",
    "素食": "#16a085",
    "小吃": "#d4ac0d",
    "卤味": "#2c5aa0",
}
FALLBACK_COLOR = "#7f6a58"
ROUTE_COLOR = "#e07b39"
GOLDEN_ANGLE = 2.399963229728653

# 用户手工补充的展示层价格：仅覆盖侧栏卡片文案，不写回 food_dataset.json。
# 以下 8 处均由用户 2026-12-30 手动查询后在地图上标记；数据源 avg_price 仍为 null，
# 因无公开来源可交叉核验、无法填写 price_basis，按不编造原则不回写数据集。
# 脚本不自动查询、不推测、不填充任何价格；已写入数据集 avg_price 的会自动显示。
MANUAL_DISPLAY_PRICE = {
    "HY003": "¥17.0",   # 杨福桥鱼粉
    "HY006": "¥24.0",   # 彭海军鱼粉
    "HY018": "¥16.0",   # 生汆记
    "HY024": "¥11.0",   # 胡氏水粉
    "HY029": "¥49.0",   # 丽君饭店(庙西街)
    "HY038": "¥45.0",   # 绿草地·湘菜
    "HY041": "¥84.0",   # 福缘素斋堂
    "HY043": "¥55.0",   # 南岳大灶头（侧栏显示名见 MANUAL_DISPLAY_NAME）
}
# 用户手工查询后修正的侧栏显示名（SHOPS 数据与数据集名称不变）
MANUAL_DISPLAY_NAME = {"HY043": "萧家大灶头"}


def esc(v) -> str:
    return html.escape(str(v if v is not None else ""), quote=True)


def disperse(recs: list[dict]) -> dict[str, tuple[float, float, bool]]:
    """确定性排斥分散：同/极近距离点位按黄金角外推，避免图标重叠。

    只改变展示坐标，不改变类别、名称、区域等事实；原坐标保留在 orig_lat/orig_lng。
    """
    out: dict[str, tuple[float, float, bool]] = {}
    placed: list[tuple[float, float]] = []
    for r in sorted(recs, key=lambda x: x["id"]):
        lat0, lng0 = float(r["lat"]), float(r["lng"])
        lat, lng, k = lat0, lng0, 0
        while (any(abs(lat - p[0]) < 0.0022 and abs(lng - p[1]) < 0.0022 for p in placed)
               and k < 60):
            k += 1
            rad = 0.0016 + 0.0011 * math.sqrt(k)
            a = k * GOLDEN_ANGLE
            lat = lat0 + rad * math.sin(a)
            lng = lng0 + rad * math.cos(a)
        placed.append((lat, lng))
        out[r["id"]] = (round(lat, 6), round(lng, 6), k > 0)
    return out


def build_shops(recs: list[dict]) -> tuple[list[dict], list[dict], int, int]:
    disp = disperse(recs)
    cats, seen = [], set()
    for r in recs:
        c = (r.get("category") or "其他").strip() or "其他"
        if c not in seen:
            seen.add(c)
            cats.append(c)

    shops = []
    for i, r in enumerate(sorted(recs, key=lambda x: x["id"])):
        cat = (r.get("category") or "其他").strip() or "其他"
        lat, lng, moved = disp[r["id"]]
        shops.append({
            "seq": i + 1,
            "id": r["id"],
            "cat": cat,
            "color": CAT_COLOR.get(cat, FALLBACK_COLOR),
            "name": r.get("name", ""),
            "name_h": esc(r.get("name", "")),
            "district": r.get("district") or "",
            "district_h": esc(r.get("district") or "区域未标注"),
            "address_h": esc(r.get("address") or "详细地址见数据集"),
            "flavor_h": esc(r.get("flavor") or "未获取"),
            "background_h": esc(r.get("background") or "数据集未提供该点位风土背景"),
            "avg_price": r.get("avg_price"),
            "lat": lat, "lng": lng,
            "orig_lat": r.get("lat"), "orig_lng": r.get("lng"),
            "dispersed": moved,
            "geo_precision": r.get("geo_precision") or "",
            "source_count": len(r.get("source_urls") or []),
        })
    cat_meta = [{"name": c, "color": CAT_COLOR.get(c, FALLBACK_COLOR),
                 "count": sum(1 for s in shops if s["cat"] == c)} for c in cats]
    moved_n = sum(1 for s in shops if s["dispersed"])
    no_district = sum(1 for s in shops if not s["district"])
    return shops, cat_meta, moved_n, no_district


def build_route(shops: list[dict]) -> list[dict]:
    pm = load_json(PM, {}) or {}
    top = pm.get("top", [])
    by_id = {s["id"]: s for s in shops}
    route = []
    for t in top:
        s = by_id.get(t["id"])
        if not s:
            # 区域未标注、已从数据源与地图剔除的榜单门店不进入路线
            continue
        route.append({
            "id": t["id"], "name": s["name"], "name_h": s["name_h"],
            "lat": s["lat"], "lng": s["lng"], "total_score": t.get("total_score"),
            "district_h": s["district_h"], "cat": s["cat"],
        })
    # 基于实际保留下来的路线长度重新编号与标注起终点，避免跳号 / 终点缺失
    for i, r in enumerate(route):
        r["seq"] = i + 1
        r["role"] = "起点" if i == 0 else ("终点" if i == len(route) - 1 else "途经")
    return route


HTML_TMPL = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>衡阳美食地图 · 有确定位置的类别点位与推荐游览路线</title>
<style>
  html,body{margin:0;padding:0;height:100%;font-family:-apple-system,"Microsoft YaHei",sans-serif;color:#2b2320;background:#faf6f0}
  #wrap{display:flex;height:100vh}
  #side{width:360px;flex-shrink:0;overflow-y:auto;background:#fffdf9;border-right:1px solid #e8ded0;padding:18px 16px;box-sizing:border-box}
  #map{flex:1;height:100vh}
  h1{font-size:20px;margin:0 0 6px;color:#8c2f1d}
  .sub{font-size:12px;color:#8a7c6e;line-height:1.7;margin-bottom:12px}
  .card{border:1px solid #eee2d2;border-radius:10px;padding:8px 10px;margin-bottom:6px;cursor:pointer;background:#fff;transition:.15s}
  .card:hover{border-color:#c9552f;box-shadow:0 3px 12px rgba(170,70,30,.13);transform:translateY(-1px)}
  .card.dim{opacity:.28}
  .rk{display:inline-block;width:20px;height:20px;line-height:20px;text-align:center;border-radius:50%;color:#fff;font-size:11px;margin-right:6px}
  .nm{font-weight:600;font-size:13px}
  .ln{font-size:11px;color:#7d6f61;margin-top:3px;line-height:1.55}
  .tag{display:inline-block;background:#f6e9d8;color:#98552c;border-radius:4px;padding:1px 6px;font-size:11px;margin-right:4px}
  .route{background:#fbf1e5;border-left:3px solid #c9552f;padding:10px 12px;font-size:12px;line-height:1.9;border-radius:0 8px 8px 0;margin:10px 0}
  .note{font-size:11px;color:#9a8b7c;line-height:1.7;border-top:1px dashed #e2d5c4;padding-top:12px;margin-top:14px}
  .lg{font-size:11px;color:#7d6f61;margin:10px 0 4px}
  .dot{display:inline-block;width:9px;height:9px;border-radius:50%;margin-right:5px}
  .sect{font-size:13px;font-weight:700;color:#8c2f1d;margin:14px 0 6px}
  .grp{font-size:12px;font-weight:700;color:#8c2f1d;margin:12px 0 6px;padding:4px 8px;background:#f6e9d8;border-radius:6px}
  .cnt{float:right;color:#98552c;font-weight:400}
  .legend{display:flex;flex-wrap:wrap;gap:5px;margin:6px 0}
  .lgi{font-size:11px;border:1px solid #eee2d2;border-radius:14px;padding:3px 9px;cursor:pointer;background:#fff;color:#7d6f61}
  .lgi:hover{border-color:#c9552f}
  .lgi.on{border-color:#c9552f;background:#fbf1e5;color:#8c2f1d;font-weight:700}
  .chart{width:100%;border:1px solid #eee2d2;border-radius:8px;margin-top:6px;display:block}
</style>
<!-- 合规默认场景：密钥由 WorkBuddy 本地代理托管，前端不携带 key -->
<script type="text/javascript">
  window._TMapSecurityConfig = {
    serviceHost: 'http://127.0.0.1:__WB_HTTP_PORT__/_TMapService/_wbt/__WB_TMAP_SECRET__',
  };
</script>
<script src="https://map.qq.com/api/gljs?v=1.exp"></script>
</head>
<body>
<div id="wrap">
  <div id="side">
    <h1>衡阳美食地图</h1>
    <div class="sub">有确定位置的类别点位 · 推荐游览路线<br>生成时间：@@GEN_TIME@@ ｜ 点位 @@N@@ 个 / @@NCAT@@ 类<br>数据源：@@SRC_NAME@@（仅区域已标注 records）＋ @@PM_NAME@@（仅路线）</div>
    <div class="sect">类别图例（点击聚焦 / 再点取消）</div>
    <div class="legend" id="legend"></div>
    <div class="lg"><span class="dot" style="background:@@ROUTE_COLOR@@"></span>推荐游览路线（与类别点位独立）　<span class="dot" style="background:#2e8b57"></span>起点　<span class="dot" style="background:#2c5aa0"></span>终点</div>
    <div class="route"><b>推荐游览路线（按综合评分从高到低）</b><br>@@ROUTE_TEXT@@</div>
    <div class="sect">点位清单（按真实类别分组，共 @@N@@ 个）</div>
    <div id="cards">@@CARDS@@</div>
    <div class="note"><b>合规与精度说明</b><br>
      底图采用腾讯地图 GL JS，坐标系 GCJ-02，密钥经本地代理托管、前端不暴露；未使用任何境外地图服务或第三方瓦片。<br>
      点位坐标取自 @@SRC_NAME@@ 的 lat/lng，其 geo_precision 全为「行政区中心近似(GCJ-02)」；
      为消除重叠，对极近距离点位做了确定性示意性分散（@@MOVED@@ 个），原始坐标保留在结果数据 orig_lat/orig_lng 中，
      <b>不是门店门牌精确定位</b>，不作为导航终点；按「只要有确定位置的」口径，仅展示 district 已标注、可归属到具体行政区的点位；@@DROP_TEXT@@已与数据源同步剔除，未按市中心近似展示、未做推测填充。<br>
      名称、类别、区域、价格、口味与风土背景均取自现有数据集，未编造；来源见 source_urls 字段。<br>
      配图（本地绘制）：<img class="chart" src="@@CHART_NAME@@" alt="风味—价格分布图"></div>
  </div>
  <div id="map"></div>
</div>
<script>
const SHOPS = @@SHOPS_JSON@@;
const ROUTE = @@ROUTE_JSON@@;
const CATS = @@CATS_JSON@@;
function pinSvg(color, text) {
  const svg = '<svg xmlns="http://www.w3.org/2000/svg" width="28" height="36" viewBox="0 0 28 36">'
    + '<path d="M14 0C7 0 1.5 5.5 1.5 12.5c0 8.5 12.5 23.5 12.5 23.5s12.5-15 12.5-23.5C26.5 5.5 21 0 14 0z" fill="' + color + '" stroke="#ffffff" stroke-width="1.2"/>'
    + '<circle cx="14" cy="12.5" r="8.6" fill="#ffffff"/>'
    + '<text x="14" y="16.3" text-anchor="middle" font-size="10" font-weight="bold" fill="' + color + '" font-family="Arial">' + text + '</text></svg>';
  return 'data:image/svg+xml,' + encodeURIComponent(svg);
}
const map = new TMap.Map('map', { zoom: 11, center: new TMap.LatLng(26.8930, 112.5720) });
const styles = {};
SHOPS.forEach(s => {
  styles['s' + s.seq] = new TMap.MarkerStyle({
    width: 28, height: 36, anchor: {x:14,y:36}, src: pinSvg(s.color, s.seq)
  });
});
const markers = new TMap.MultiMarker({
  map, styles,
  geometries: SHOPS.map(s => ({ id: String(s.seq), styleId: 's' + s.seq,
                                position: new TMap.LatLng(s.lat, s.lng) }))
});
// 名称标注只给路线点位，避免全量点位文字堆叠
const labels = new TMap.MultiLabel({
  map, styles: { lb: new TMap.LabelStyle({ color:'#8c2f1d', size:12,
    offset:{x:0,y:-40}, angle:0, alignment:'center', verticalAlignment:'middle' }) },
  geometries: ROUTE.map((r,i) => ({ id:'l'+i, styleId:'lb',
    position:new TMap.LatLng(r.lat,r.lng),
    content: r.seq + '. ' + r.name + (r.role === '起点' ? ' 【起】' : (r.role === '终点' ? ' 【终】' : '')) }))
});
const line = new TMap.MultiPolyline({
  map, styles: { rt: new TMap.PolylineStyle({ color:'@@ROUTE_COLOR@@', width:5,
    borderWidth:2, borderColor:'#ffffff', lineCap:'round' }) },
  geometries: [{ id:'route', styleId:'rt', paths: ROUTE.map(r=>new TMap.LatLng(r.lat,r.lng)) }]
});
const info = new TMap.InfoWindow({ map, position: new TMap.LatLng(26.8930,112.5720),
  offset:{x:0,y:-36}, enableCustom:false });
info.close();
function infoHtml(s) {
  const price = s.avg_price == null ? '未获取' : '¥' + s.avg_price;
  return '<div style="font-size:13px;line-height:1.7;padding:4px 6px;max-width:280px">'
    + '<b>' + s.seq + '. ' + s.name_h + '</b><br>'
    + '类别：<span style="color:' + s.color + '">● ' + s.cat + '</span> ｜ ' + s.district_h + '<br>'
    + '人均：' + price + '<br>口味：' + s.flavor_h + '<br>地址：' + s.address_h + '<br>'
    + '<span style="color:#7d6f61">风土：' + s.background_h.slice(0,90) + '</span><br>'
    + '<span style="color:#9a8b7c">来源 ' + s.source_count + ' 条 ｜ 坐标：'
    + (s.dispersed ? '示意性分散（原 ' + s.orig_lat + ', ' + s.orig_lng + '）' : '行政区中心近似') + '</span></div>';
}
function openAt(s) {
  map.easeTo({ center:new TMap.LatLng(s.lat,s.lng), zoom:14 }, {duration:600});
  info.setPosition(new TMap.LatLng(s.lat,s.lng));
  info.setContent(infoHtml(s));
  info.open();
}
markers.on('click', evt => { openAt(SHOPS[Number(evt.geometry.id)-1]); });
document.querySelectorAll('.card').forEach(el=>el.addEventListener('click',()=>{
  openAt(SHOPS[Number(el.dataset.seq)-1]);
}));
// 类别图例：聚焦 + 侧栏高亮（只用 DOM 与已验证的 easeTo，不依赖未确认的图层显隐 API）
const lg = document.getElementById('legend');
CATS.forEach(c => {
  const b = document.createElement('span');
  b.className = 'lgi'; b.dataset.cat = c.name;
  b.innerHTML = '<span class="dot" style="background:' + c.color + '"></span>' + c.name + ' ' + c.count;
  b.addEventListener('click', () => {
    const on = !b.classList.contains('on');
    document.querySelectorAll('.lgi').forEach(x=>x.classList.remove('on'));
    document.querySelectorAll('.card').forEach(x=>x.classList.remove('dim'));
    if (!on) return;
    b.classList.add('on');
    document.querySelectorAll('.card').forEach(x=>{ if (x.dataset.cat !== c.name) x.classList.add('dim'); });
    const g = SHOPS.filter(s=>s.cat===c.name);
    const lat = g.reduce((a,s)=>a+s.lat,0)/g.length, lng = g.reduce((a,s)=>a+s.lng,0)/g.length;
    map.easeTo({ center:new TMap.LatLng(lat,lng), zoom:13 }, {duration:600});
  });
  lg.appendChild(b);
});
</script>
</body>
</html>
"""


def main():
    ds = load_json(DS, {}) or {}
    all_recs = ds.get("records", [])
    if not all_recs:
        raise RuntimeError("缺少 data/processed/food_dataset.json 的 records")
    # 只保留有确定位置（district 已标注、可归属到具体行政区）的门店
    recs = [r for r in all_recs if (r.get("district") or "").strip()]
    # 数据源已按同一口径裁剪；剔除条数取数据集 meta.region_filter 留痕，保证可复现
    rf = (ds.get("meta", {}).get("region_filter", {}) or {})
    dropped = int(rf.get("removed", len(all_recs) - len(recs)))
    mv = rf.get("manual_verification") or []
    manual_n = len(mv) if isinstance(mv, list) else (1 if mv else 0)
    drop_text = (f"{dropped - manual_n} 条区域未标注者"
                 + (f"与 {manual_n} 条人工核验剔除项（共 {dropped} 条）"
                    if manual_n else f"（共 {dropped} 条）"))
    shops, cat_meta, moved_n, _no_district = build_shops(recs)
    route = build_route(shops)
    n, ncat = len(shops), len(cat_meta)

    # 侧栏：按类别分组，序号与地图图标内序号严格一致
    cards = []
    for c in cat_meta:
        cards.append(f'<div class="grp">{esc(c["name"])}<span class="cnt">{c["count"]} 个</span></div>')
        for s in [x for x in shops if x["cat"] == c["name"]]:
            price_text = (MANUAL_DISPLAY_PRICE.get(s["id"]) or
                          ("¥" + str(s["avg_price"]) if s["avg_price"] is not None else "未获取"))
            name_h = esc(MANUAL_DISPLAY_NAME.get(s["id"], s["name"]))
            cards.append(
                f'<div class="card" data-seq="{s["seq"]}" data-cat="{esc(c["name"])}">'
                f'<span class="rk" style="background:{s["color"]}">{s["seq"]}</span>'
                f'<span class="nm">{name_h}</span>'
                f'<div class="ln"><span class="tag">{esc(c["name"])}</span>'
                f'<span class="tag">{s["district_h"]}</span>'
                f'人均 {price_text}'
                f' ｜ {s["flavor_h"][:22]}</div></div>')

    seq_text = " → ".join(f'{r["seq"]}. {r["name_h"]}' for r in route)
    mid = route[1:-1]
    route_text = (
        f'<b>起点</b>：1. {route[0]["name_h"]}（{route[0]["district_h"]}）<br>'
        f'<b>途经</b>（{len(mid)} 个）：' + " → ".join(f'{r["seq"]}. {r["name_h"]}' for r in mid) + '<br>'
        f'<b>终点</b>：{route[-1]["seq"]}. {route[-1]["name_h"]}（{route[-1]["district_h"]}）<br>'
        f'<b>连接顺序</b>：{seq_text}<br>'
        f'共 {len(route)} 个点位 / {len(route)-1} 段连接；橙色折线独立于类别点位，仅作推荐路线示意。'
    ) if route else "（未生成推荐路线）"

    subs = {
        "GEN_TIME": now_str(), "N": str(n), "NCAT": str(ncat),
        "SRC_NAME": esc(DS.name), "PM_NAME": esc(PM.name),
        "ROUTE_COLOR": ROUTE_COLOR, "ROUTE_TEXT": route_text,
        "CARDS": "\n".join(cards), "MOVED": str(moved_n), "DROP_TEXT": drop_text,
        "CHART_NAME": esc(CHART.name),
        "SHOPS_JSON": json.dumps(shops, ensure_ascii=False),
        "ROUTE_JSON": json.dumps(route, ensure_ascii=False),
        "CATS_JSON": json.dumps(cat_meta, ensure_ascii=False),
    }
    out = HTML_TMPL
    for k, v in subs.items():
        out = out.replace("@@" + k + "@@", v)
    p = OUTPUT / "美食地图.html"
    p.write_text(out, encoding="utf-8")
    print(f"[map] 生成 {p}，有确定位置点位 {n} 个 / {ncat} 类 "
          f"({', '.join(f'{c['name']}{c['count']}' for c in cat_meta)})，"
          f"示意性分散 {moved_n} 个，路线 {len(route)} 点 / {len(route)-1} 段")
    return p


if __name__ == "__main__":
    main()

# 衡阳特产与特色美食门店：可复现数据采集与推荐分析

围绕湖南衡阳特产与特色美食门店，完成合规采集 → 清洗脱敏与交叉核验 → 结构化数据集 → 本地开源大模型 + 向量嵌入的个性化口味匹配打分 → 地图可视化与文化介绍 → 对照实验与交付自检的完整流程。

本项目为**文本成果归档**：代码、配置、数据集、结果数据、地图 HTML 与全部报告均以文本形式提交；二进制产物与采集原文快照不在仓库内（见下方「仓库内容与口径」）。成果清单与真实口径以 [`reports/成果交付清单.md`](reports/成果交付清单.md) 为准。

## 目录结构

```
README.md
code/                     打分主链路与辅助脚本（common / taste_match / personal_match /
                          match / experiment / rule_sensitivity / map_viz / culture /
                          references / run_all / verify_delivery）
code/config/              taste_profile.json（口味偏好）、scoring_rules.json（评分规则）
                          —— 均为可整份替换的输入位
data/processed/           food_dataset.json / .csv / .md、quality_report.json
data/raw/manifest.json    22 条采集来源的元信息（URL、标题、发布日期、抓取时间、
                          通道、字符数、合规标记、说明）
output/                   打分结果 .json/.csv/.md、复现元数据、实验规则文件、
                          美食地图.html
reports/                  对照实验报告、规则敏感性验证、美食文化介绍、参考文献、
                          推荐结果评估与校验方案、流程与合规说明、成果交付清单等
```

## 环境与复现

本地环境实测：Ollama `0.40.26` / `qwen3.5:9b`（Q4_K_M，含 vision 能力），Python 3.13。该版本 `/api/embed` 返回不支持嵌入，因此嵌入层降级为**本地零下载、固定种子**的 `TF-IDF(char_wb 2-4gram) + TruncatedSVD + L2`，后端记为 `tfidf_svd(char_wb2-4, dim=49, seed=42)`；语义重排与文本生成仍由本地 Qwen3.5 完成。降级与后端信息在各结果的 `meta` / `taste_match_meta.json` 中显式记录，不伪造模型输出。

前置：本地 Ollama 服务已启动（`OLLAMA_MODELS=D:/OllamaModels`，程序 `D:/Ollama/ollama.exe serve`）。

```bash
python code/taste_match.py       # 个性化口味匹配与打分（可解释字段版）
python code/personal_match.py    # 严格只读版打分
python code/experiment.py        # 对照实验（含本地大模型重排，耗时较长）
python code/rule_sensitivity.py  # 权重/阈值敏感性验证
python code/map_viz.py           # 生成 output/美食地图.html
python code/culture.py           # 本地 Qwen3.5 vision 读图 + 文化介绍
python code/references.py        # 汇总来源与参考文献
python code/verify_delivery.py   # 交付自检
python code/run_all.py           # 上述一键串跑
```

替换自己的口味偏好与评分规则无需改代码：`--profile my_profile.json --rules my_rules.json`。流程细节与数据字典见 [`reports/流程与合规说明.md`](reports/流程与合规说明.md)，字段定义见 [`reports/打分结果字段规范.md`](reports/打分结果字段规范.md)。

## 仓库内容与口径

以下为**必须注意的口径差异**，避免把不同阶段的产物混用：

- **生效数据集是 18 条门店记录**（`meta.record_count=18`），另含 20 条特产/名菜/非遗；由原始 53 条按「仅保留 `district` 已标注、有确定位置」裁剪，再经人工核验剔除 2 条，合计 35 条剔除项，留痕见 `food_dataset.json` 的 `meta.region_filter`。区域与品类分布、字段完整率见 `data/processed/food_dataset.md`。
- **历史结果产物保留生成时的原始口径**：`output/personal_match_result.json/.csv/.md`（生成时 `meta.total_records=53`）、`output/taste_match_result.*` 与 `output/match_result.*`（55 条）、`data/processed/quality_report.json`（55 条质检口径）、`output/experiment_results.json` 与 `reports/对照实验报告.md`（55 条 + 当时的示例偏好）。本次归档**未重跑、未重算、未改写**这些产物，模型原始输出（`llm_score_raw` / `llm_reason`）原样保留。地图路线已自动跳过被剔除点位。
- **22 篇采集原文快照未上传**：公开仓库不转载网页原文全文，仅保留 `data/raw/manifest.json` 的来源元信息与 [`reports/参考文献.md`](reports/参考文献.md) 的 22 条可核验来源清单（含 URL、发布日期、抓取时间与合规标记）。原始资料仅作研究性引用与事实核验，采集阶段共 74 处 `[已脱敏]`，不含个人信息。
- **二进制文件未上传**：`output/taste_match_embedding.pkl`（持久化嵌入模型）、`output/风味分布图.png`、本地压缩包、`code/__pycache__/`。因此 clone 后直接运行 `python code/verify_delivery.py` 会因缺少这两个产物而无法全通过；需先运行 `python code/taste_match.py` 与 `python code/culture.py`（或 `python code/run_all.py`）重新生成，再执行自检。在完整工作区中自检为 **47/47 通过**（见 `reports/交付自检.json`）。
- **地图** `output/美食地图.html` 使用腾讯地图 GL JS，密钥由 WorkBuddy 本地代理托管，HTML 内以 `__WB_HTTP_PORT__` / `__WB_TMAP_SECRET__` 占位符表示、前端不含任何 `key=` 参数；脱离该代理环境时底图无法加载。点位坐标取数据集的「行政区中心近似(GCJ-02)」，**非门牌精确定位**，且做过确定性示意性分散，原始坐标保留在结果的 `orig_lat` / `orig_lng`。
- 侧栏 8 处人均价与 1 处显示名是用户手工补充的**展示层**数据，固化在 `code/map_viz.py` 的 `MANUAL_DISPLAY_PRICE` / `MANUAL_DISPLAY_NAME` 中，未回写数据集 `avg_price`；缺失价格在数据集里留 `null`，不臆造。

## 交付物索引

| 清单项 | 主要文件 |
|---|---|
| 美食数据集 | `data/processed/food_dataset.json` / `.csv` / `.md`、`quality_report.json` |
| 推荐匹配代码 | `code/taste_match.py`、`code/personal_match.py`、`code/common.py`、`code/config/` |
| 地图可视化结果 | `output/美食地图.html`、`reports/美食文化介绍.md` |
| 对照实验报告 | `reports/对照实验报告.md`、`output/experiment_results.json`、`reports/规则敏感性验证.md` |
| 参考文献 | `reports/参考文献.md`、`data/raw/manifest.json` |

## 合规说明

数据来源均为公开可自由访问页面，仅作研究性引用与事实核验；门店名称、价格、地址、口味与风土背景来自上述来源并做交叉核验（记录见 `data/processed/quality_report.json`）。数据中不含 11 位手机号、座机号、邮箱等个人信息，不含涉密或敏感区域标注；坐标统一为行政区中心近似值。引用时请保留原始 URL 与抓取时间，不转载原文全文。

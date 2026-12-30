# 衡阳店铺个性化口味匹配与打分结果

- 运行时间：2026-12-29 10:59:29
- 口味偏好：`示例预设：重鲜辣浓汤 + 高性价比早餐党`（D:\去ai特征项目\美食\code\config\taste_profile.json）
- 评分规则：`示例规则：口味优先 + 性价比硬约束`（D:\去ai特征项目\美食\code\config\scoring_rules.json）
- 待筛选店铺资料：D:\去ai特征项目\美食\data\processed\food_dataset.json，共 55 条
- 向量嵌入后端：`tfidf_svd(char_wb2-4, dim=49, seed=42)`，固定种子 42，模型已持久化到 `output/taste_match_embedding.pkl`
- 本地大模型通道：`ollama/qwen3.5:9b @ http://127.0.0.1:11434`（ok，调用 4 次，耗时 32.17s）
- 既定前提：会调用本地大模型；模型分析数据（原始数值、措辞、字段、顺序、格式）原样落盘与呈现，不改写、不润色、不优化、不美化、不补全、不重新组织。
- 归一化权重：{"taste_sim": 0.4, "value_score": 0.25, "rule_score": 0.15, "llm_score": 0.2}
- 生效筛选阈值：{"min_taste_sim": 0.1, "min_value_score": 0.55, "high_value_label": 0.55, "high_taste_label": 0.35}
- 硬过滤后候选 49 家（剔除 6 家）；通过筛选阈值 6 家；榜单取其中总分最高的 6 家
- 价格口径：9 家有价格、40 家缺失（性价比按中性 0.45 处理，未猜值）；其中 2 家为「单品一碗价」而非人均，已逐条透出 price_basis，未做换算

## 一、匹配总分榜单（按总分降序）

| 排名 | 店铺名称 | 区域 | 人均 | 总分 | 口味匹配分 | 性价比分 | 规则分 | 大模型分 | 通过阈值 | 推荐 |
|---:|---|---|---:|---:|---:|---:|---:|---:|:---:|:---:|
| 1 | 华新胖子鱼粉(衡阳总店) | 蒸湘区 | 20.0 | **85.47** | 0.7742 | 0.7962 | 1.0000 | 0.9800 | 是 | 是 |
| 2 | 罗记鱼粉 |  | 15.0 | **71.16** | 0.5456 | 0.8414 | 0.6600 | 0.9200 | 是 | 是 |
| 5 | 紫竹林卤粉 | 雁峰区 | 12.0 | **66.60** | 0.4922 | 0.8467 | 0.4900 | 0.9200 | 是 | 是 |
| 8 | 紫巾米粉 |  | 18.0 | **62.28** | 0.3820 | 0.8200 | 0.5400 | 0.9200 | 是 | 是 |
| 10 | 李字号臭豆腐 |  | 16.0 | **60.96** | 0.4200 | 0.8362 | 0.5100 | 0.7800 | 是 | 是 |
| 21 | 322猪肉米粉铺 | 蒸湘区 | 17.0 | **36.61** | 0.1685 | 0.8290 | 0.6100 | 0.0000 | 是 | 否 |

## 二、关键匹配理由 / 主要扣分点 / 对应评分规则依据

### 1. 华新胖子鱼粉(衡阳总店)（总分 85.47）

- 总分计算式：`100 × (0.4000×0.7742 + 0.2500×0.7962 + 0.1500×1.0000 + 0.2000×0.9800) = 85.47`
- **关键匹配理由**
  - [分项正向贡献] 口味匹配分 0.7742，按 weights.taste_sim=0.4000 计入总分，贡献 30.97 分
  - [分项正向贡献] 性价比分 0.7962，按 weights.value_score=0.2500 计入总分，贡献 19.91 分
  - [分项正向贡献] 本地大模型重排分 0.9800，按 weights.llm_score=0.2000 计入总分，贡献 19.60 分
  - [评分规则命中] 命中偏好:鱼粉
  - [评分规则命中] 命中偏好:现杀
  - [评分规则命中] 命中偏好:老字号
  - [评分规则命中] 命中偏好:浓汤
  - [评分规则命中] 命中偏好:渣江米粉
- **主要扣分点**
  - [分项加权损失] 口味匹配分 0.7742（weights.taste_sim=0.4000），相对满分损失 9.03 分
  - [分项加权损失] 性价比分 0.7962（weights.value_score=0.2500），相对满分损失 5.09 分
  - [分项加权损失] 本地大模型重排分 0.9800（weights.llm_score=0.2000），相对满分损失 0.40 分
- **对应评分规则依据**
  - `weights.taste_sim` = `0.4` → 口味匹配分 0.7742 × 归一化权重 0.4000 × 100
  - `weights.value_score` = `0.25` → 性价比分 0.7962 × 归一化权重 0.2500 × 100
  - `weights.rule_score` = `0.15` → 规则命中分 1.0000 × 归一化权重 0.1500 × 100
  - `weights.llm_score` = `0.2` → 本地大模型重排分 0.9800 × 归一化权重 0.2000 × 100
  - `thresholds.min_taste_sim` = `0.1` → taste_sim 0.7742 VS min_taste_sim=0.1，达标
  - `thresholds.min_value_score` = `0.55` → value_score 0.7962 VS min_value_score=0.55，达标
  - `thresholds.high_value_label` = `0.55` → 标签/附加阈值 high_value_label=0.55
  - `thresholds.high_taste_label` = `0.35` → 标签/附加阈值 high_taste_label=0.35
  - `hard_filters.max_avg_price` = `60` → 硬过滤条件，本店已通过
  - `hard_filters.exclude_tags` = `['高端宴请']` → 硬过滤条件，本店已通过
  - `hard_filters.districts_allowlist` = `[]` → 未启用
  - `embed.method / embed.dim / embed.seed` = `tfidf_svd / 64 / 42` → 实际嵌入后端 tfidf_svd(char_wb2-4, dim=49, seed=42)
  - `llm.enabled / llm.model / llm.base_url` = `True / qwen3.5:9b / http://127.0.0.1:11434` → 本地大模型通道 ollama/qwen3.5:9b @ http://127.0.0.1:11434（ok），模型产出原样落盘
  - `rerank_pool / topk` = `20 / 12` → 重排候选池大小 / 榜单长度
  - `taste_profile.budget_max / price_sweet_spot` = `60 / 18` → value_score() 的预算上限与甜点价参数
  - `taste_profile.require_high_value / require_high_taste` = `True / False` → 为真时把 high_value_label / high_taste_label 升级为筛选门槛；上方 thresholds 已列出生效后的值
  - `total_score 计算式` = `100 × (0.4000×0.7742 + 0.2500×0.7962 + 0.1500×1.0000 + 0.2000×0.9800) = 85.47` → 总分 = 100 × Σ(归一化权重 × 分项得分)

### 2. 罗记鱼粉（总分 71.16）

- 总分计算式：`100 × (0.4000×0.5456 + 0.2500×0.8414 + 0.1500×0.6600 + 0.2000×0.9200) = 71.16`
- **关键匹配理由**
  - [分项正向贡献] 口味匹配分 0.5456，按 weights.taste_sim=0.4000 计入总分，贡献 21.82 分
  - [分项正向贡献] 性价比分 0.8414，按 weights.value_score=0.2500 计入总分，贡献 21.04 分
  - [分项正向贡献] 本地大模型重排分 0.9200，按 weights.llm_score=0.2000 计入总分，贡献 18.40 分
  - [评分规则命中] 命中偏好:鱼粉
  - [评分规则命中] 命中偏好:现杀
  - [评分规则命中] 命中偏好:浓汤
  - [评分规则命中] 风味:鲜
  - [评分规则命中] 风味:浓汤
- **主要扣分点**
  - [分项加权损失] 口味匹配分 0.5456（weights.taste_sim=0.4000），相对满分损失 18.18 分
  - [分项加权损失] 规则命中分 0.6600（weights.rule_score=0.1500），相对满分损失 5.10 分
  - [分项加权损失] 性价比分 0.8414（weights.value_score=0.2500），相对满分损失 3.96 分
  - [分项加权损失] 本地大模型重排分 0.9200（weights.llm_score=0.2000），相对满分损失 1.60 分
  - [价格口径限制] 价格口径为「单品，src_05「禾花鱼或者黄沙古粉，15块钱一大碗」，非人均」即单品一碗价而非人均，性价比分可能偏高，属公开来源口径限制，未换算
  - [区域未命中] 区域「未标注」不在偏好区域，规则分缺 0.10 区域加成
  - [荣誉缺口] 无 honors 榜单/荣誉记录，规则分缺 0.20 加成
- **对应评分规则依据**
  - `weights.taste_sim` = `0.4` → 口味匹配分 0.5456 × 归一化权重 0.4000 × 100
  - `weights.value_score` = `0.25` → 性价比分 0.8414 × 归一化权重 0.2500 × 100
  - `weights.rule_score` = `0.15` → 规则命中分 0.6600 × 归一化权重 0.1500 × 100
  - `weights.llm_score` = `0.2` → 本地大模型重排分 0.9200 × 归一化权重 0.2000 × 100
  - `thresholds.min_taste_sim` = `0.1` → taste_sim 0.5456 VS min_taste_sim=0.1，达标
  - `thresholds.min_value_score` = `0.55` → value_score 0.8414 VS min_value_score=0.55，达标
  - `thresholds.high_value_label` = `0.55` → 标签/附加阈值 high_value_label=0.55
  - `thresholds.high_taste_label` = `0.35` → 标签/附加阈值 high_taste_label=0.35
  - `hard_filters.max_avg_price` = `60` → 硬过滤条件，本店已通过
  - `hard_filters.exclude_tags` = `['高端宴请']` → 硬过滤条件，本店已通过
  - `hard_filters.districts_allowlist` = `[]` → 未启用
  - `embed.method / embed.dim / embed.seed` = `tfidf_svd / 64 / 42` → 实际嵌入后端 tfidf_svd(char_wb2-4, dim=49, seed=42)
  - `llm.enabled / llm.model / llm.base_url` = `True / qwen3.5:9b / http://127.0.0.1:11434` → 本地大模型通道 ollama/qwen3.5:9b @ http://127.0.0.1:11434（ok），模型产出原样落盘
  - `rerank_pool / topk` = `20 / 12` → 重排候选池大小 / 榜单长度
  - `taste_profile.budget_max / price_sweet_spot` = `60 / 18` → value_score() 的预算上限与甜点价参数
  - `taste_profile.require_high_value / require_high_taste` = `True / False` → 为真时把 high_value_label / high_taste_label 升级为筛选门槛；上方 thresholds 已列出生效后的值
  - `total_score 计算式` = `100 × (0.4000×0.5456 + 0.2500×0.8414 + 0.1500×0.6600 + 0.2000×0.9200) = 71.16` → 总分 = 100 × Σ(归一化权重 × 分项得分)

### 5. 紫竹林卤粉（总分 66.60）

- 总分计算式：`100 × (0.4000×0.4922 + 0.2500×0.8467 + 0.1500×0.4900 + 0.2000×0.9200) = 66.60`
- **关键匹配理由**
  - [分项正向贡献] 性价比分 0.8467，按 weights.value_score=0.2500 计入总分，贡献 21.17 分
  - [分项正向贡献] 口味匹配分 0.4922，按 weights.taste_sim=0.4000 计入总分，贡献 19.69 分
  - [分项正向贡献] 本地大模型重排分 0.9200，按 weights.llm_score=0.2000 计入总分，贡献 18.40 分
  - [评分规则命中] 命中偏好:卤粉
  - [评分规则命中] 风味:鲜
  - [评分规则命中] 风味:卤香
  - [评分规则命中] 偏好区域
  - [评分规则命中] 偏好品类
- **主要扣分点**
  - [分项加权损失] 口味匹配分 0.4922（weights.taste_sim=0.4000），相对满分损失 20.31 分
  - [分项加权损失] 规则命中分 0.4900（weights.rule_score=0.1500），相对满分损失 7.65 分
  - [分项加权损失] 性价比分 0.8467（weights.value_score=0.2500），相对满分损失 3.83 分
  - [分项加权损失] 本地大模型重排分 0.9200（weights.llm_score=0.2000），相对满分损失 1.60 分
  - [价格口径限制] 价格口径为「单品，src_05「卤粉12块钱一大碗」，非人均；无其他来源价格」即单品一碗价而非人均，性价比分可能偏高，属公开来源口径限制，未换算
  - [荣誉缺口] 无 honors 榜单/荣誉记录，规则分缺 0.20 加成
- **对应评分规则依据**
  - `weights.taste_sim` = `0.4` → 口味匹配分 0.4922 × 归一化权重 0.4000 × 100
  - `weights.value_score` = `0.25` → 性价比分 0.8467 × 归一化权重 0.2500 × 100
  - `weights.rule_score` = `0.15` → 规则命中分 0.4900 × 归一化权重 0.1500 × 100
  - `weights.llm_score` = `0.2` → 本地大模型重排分 0.9200 × 归一化权重 0.2000 × 100
  - `thresholds.min_taste_sim` = `0.1` → taste_sim 0.4922 VS min_taste_sim=0.1，达标
  - `thresholds.min_value_score` = `0.55` → value_score 0.8467 VS min_value_score=0.55，达标
  - `thresholds.high_value_label` = `0.55` → 标签/附加阈值 high_value_label=0.55
  - `thresholds.high_taste_label` = `0.35` → 标签/附加阈值 high_taste_label=0.35
  - `hard_filters.max_avg_price` = `60` → 硬过滤条件，本店已通过
  - `hard_filters.exclude_tags` = `['高端宴请']` → 硬过滤条件，本店已通过
  - `hard_filters.districts_allowlist` = `[]` → 未启用
  - `embed.method / embed.dim / embed.seed` = `tfidf_svd / 64 / 42` → 实际嵌入后端 tfidf_svd(char_wb2-4, dim=49, seed=42)
  - `llm.enabled / llm.model / llm.base_url` = `True / qwen3.5:9b / http://127.0.0.1:11434` → 本地大模型通道 ollama/qwen3.5:9b @ http://127.0.0.1:11434（ok），模型产出原样落盘
  - `rerank_pool / topk` = `20 / 12` → 重排候选池大小 / 榜单长度
  - `taste_profile.budget_max / price_sweet_spot` = `60 / 18` → value_score() 的预算上限与甜点价参数
  - `taste_profile.require_high_value / require_high_taste` = `True / False` → 为真时把 high_value_label / high_taste_label 升级为筛选门槛；上方 thresholds 已列出生效后的值
  - `total_score 计算式` = `100 × (0.4000×0.4922 + 0.2500×0.8467 + 0.1500×0.4900 + 0.2000×0.9200) = 66.60` → 总分 = 100 × Σ(归一化权重 × 分项得分)

### 8. 紫巾米粉（总分 62.28）

- 总分计算式：`100 × (0.4000×0.3820 + 0.2500×0.8200 + 0.1500×0.5400 + 0.2000×0.9200) = 62.28`
- **关键匹配理由**
  - [分项正向贡献] 性价比分 0.8200，按 weights.value_score=0.2500 计入总分，贡献 20.50 分
  - [分项正向贡献] 本地大模型重排分 0.9200，按 weights.llm_score=0.2000 计入总分，贡献 18.40 分
  - [分项正向贡献] 口味匹配分 0.3820，按 weights.taste_sim=0.4000 计入总分，贡献 15.28 分
  - [评分规则命中] 命中偏好:鱼粉
  - [评分规则命中] 命中偏好:浓汤
  - [评分规则命中] 风味:鲜
  - [评分规则命中] 风味:浓汤
  - [评分规则命中] 偏好品类
- **主要扣分点**
  - [分项加权损失] 口味匹配分 0.3820（weights.taste_sim=0.4000），相对满分损失 24.72 分
  - [分项加权损失] 规则命中分 0.5400（weights.rule_score=0.1500），相对满分损失 6.90 分
  - [分项加权损失] 性价比分 0.8200（weights.value_score=0.2500），相对满分损失 4.50 分
  - [分项加权损失] 本地大模型重排分 0.9200（weights.llm_score=0.2000），相对满分损失 1.60 分
  - [区域未命中] 区域「未标注」不在偏好区域，规则分缺 0.10 区域加成
  - [荣誉缺口] 无 honors 榜单/荣誉记录，规则分缺 0.20 加成
- **对应评分规则依据**
  - `weights.taste_sim` = `0.4` → 口味匹配分 0.3820 × 归一化权重 0.4000 × 100
  - `weights.value_score` = `0.25` → 性价比分 0.8200 × 归一化权重 0.2500 × 100
  - `weights.rule_score` = `0.15` → 规则命中分 0.5400 × 归一化权重 0.1500 × 100
  - `weights.llm_score` = `0.2` → 本地大模型重排分 0.9200 × 归一化权重 0.2000 × 100
  - `thresholds.min_taste_sim` = `0.1` → taste_sim 0.3820 VS min_taste_sim=0.1，达标
  - `thresholds.min_value_score` = `0.55` → value_score 0.8200 VS min_value_score=0.55，达标
  - `thresholds.high_value_label` = `0.55` → 标签/附加阈值 high_value_label=0.55
  - `thresholds.high_taste_label` = `0.35` → 标签/附加阈值 high_taste_label=0.35
  - `hard_filters.max_avg_price` = `60` → 硬过滤条件，本店已通过
  - `hard_filters.exclude_tags` = `['高端宴请']` → 硬过滤条件，本店已通过
  - `hard_filters.districts_allowlist` = `[]` → 未启用
  - `embed.method / embed.dim / embed.seed` = `tfidf_svd / 64 / 42` → 实际嵌入后端 tfidf_svd(char_wb2-4, dim=49, seed=42)
  - `llm.enabled / llm.model / llm.base_url` = `True / qwen3.5:9b / http://127.0.0.1:11434` → 本地大模型通道 ollama/qwen3.5:9b @ http://127.0.0.1:11434（ok），模型产出原样落盘
  - `rerank_pool / topk` = `20 / 12` → 重排候选池大小 / 榜单长度
  - `taste_profile.budget_max / price_sweet_spot` = `60 / 18` → value_score() 的预算上限与甜点价参数
  - `taste_profile.require_high_value / require_high_taste` = `True / False` → 为真时把 high_value_label / high_taste_label 升级为筛选门槛；上方 thresholds 已列出生效后的值
  - `total_score 计算式` = `100 × (0.4000×0.3820 + 0.2500×0.8200 + 0.1500×0.5400 + 0.2000×0.9200) = 62.28` → 总分 = 100 × Σ(归一化权重 × 分项得分)

### 10. 李字号臭豆腐（总分 60.96）

- 总分计算式：`100 × (0.4000×0.4200 + 0.2500×0.8362 + 0.1500×0.5100 + 0.2000×0.7800) = 60.96`
- **关键匹配理由**
  - [分项正向贡献] 性价比分 0.8362，按 weights.value_score=0.2500 计入总分，贡献 20.91 分
  - [分项正向贡献] 口味匹配分 0.4200，按 weights.taste_sim=0.4000 计入总分，贡献 16.80 分
  - [分项正向贡献] 本地大模型重排分 0.7800，按 weights.llm_score=0.2000 计入总分，贡献 15.60 分
  - [评分规则命中] 命中偏好:老字号
  - [评分规则命中] 风味:辣
  - [评分规则命中] 榜单荣誉
  - [评分规则命中] 偏好品类
- **主要扣分点**
  - [分项加权损失] 口味匹配分 0.4200（weights.taste_sim=0.4000），相对满分损失 23.20 分
  - [分项加权损失] 规则命中分 0.5100（weights.rule_score=0.1500），相对满分损失 7.35 分
  - [分项加权损失] 本地大模型重排分 0.7800（weights.llm_score=0.2000），相对满分损失 4.40 分
  - [分项加权损失] 性价比分 0.8362（weights.value_score=0.2500），相对满分损失 4.09 分
  - [区域未命中] 区域「未标注」不在偏好区域，规则分缺 0.10 区域加成
- **对应评分规则依据**
  - `weights.taste_sim` = `0.4` → 口味匹配分 0.4200 × 归一化权重 0.4000 × 100
  - `weights.value_score` = `0.25` → 性价比分 0.8362 × 归一化权重 0.2500 × 100
  - `weights.rule_score` = `0.15` → 规则命中分 0.5100 × 归一化权重 0.1500 × 100
  - `weights.llm_score` = `0.2` → 本地大模型重排分 0.7800 × 归一化权重 0.2000 × 100
  - `thresholds.min_taste_sim` = `0.1` → taste_sim 0.4200 VS min_taste_sim=0.1，达标
  - `thresholds.min_value_score` = `0.55` → value_score 0.8362 VS min_value_score=0.55，达标
  - `thresholds.high_value_label` = `0.55` → 标签/附加阈值 high_value_label=0.55
  - `thresholds.high_taste_label` = `0.35` → 标签/附加阈值 high_taste_label=0.35
  - `hard_filters.max_avg_price` = `60` → 硬过滤条件，本店已通过
  - `hard_filters.exclude_tags` = `['高端宴请']` → 硬过滤条件，本店已通过
  - `hard_filters.districts_allowlist` = `[]` → 未启用
  - `embed.method / embed.dim / embed.seed` = `tfidf_svd / 64 / 42` → 实际嵌入后端 tfidf_svd(char_wb2-4, dim=49, seed=42)
  - `llm.enabled / llm.model / llm.base_url` = `True / qwen3.5:9b / http://127.0.0.1:11434` → 本地大模型通道 ollama/qwen3.5:9b @ http://127.0.0.1:11434（ok），模型产出原样落盘
  - `rerank_pool / topk` = `20 / 12` → 重排候选池大小 / 榜单长度
  - `taste_profile.budget_max / price_sweet_spot` = `60 / 18` → value_score() 的预算上限与甜点价参数
  - `taste_profile.require_high_value / require_high_taste` = `True / False` → 为真时把 high_value_label / high_taste_label 升级为筛选门槛；上方 thresholds 已列出生效后的值
  - `total_score 计算式` = `100 × (0.4000×0.4200 + 0.2500×0.8362 + 0.1500×0.5100 + 0.2000×0.7800) = 60.96` → 总分 = 100 × Σ(归一化权重 × 分项得分)

### 21. 322猪肉米粉铺（总分 36.61）

- 总分计算式：`100 × (0.4000×0.1685 + 0.2500×0.8290 + 0.1500×0.6100 + 0.2000×0.0000) = 36.61`
- **关键匹配理由**
  - [分项正向贡献] 性价比分 0.8290，按 weights.value_score=0.2500 计入总分，贡献 20.72 分
  - [分项正向贡献] 规则命中分 0.6100，按 weights.rule_score=0.1500 计入总分，贡献 9.15 分
  - [分项正向贡献] 口味匹配分 0.1685，按 weights.taste_sim=0.4000 计入总分，贡献 6.74 分
  - [评分规则命中] 命中偏好:浓汤
  - [评分规则命中] 风味:鲜
  - [评分规则命中] 风味:辣
  - [评分规则命中] 风味:浓汤
  - [评分规则命中] 榜单荣誉
- **主要扣分点**
  - [分项加权损失] 口味匹配分 0.1685（weights.taste_sim=0.4000），相对满分损失 33.26 分
  - [分项加权损失] 本地大模型重排分 0.0000（weights.llm_score=0.2000），相对满分损失 20.00 分
  - [分项加权损失] 规则命中分 0.6100（weights.rule_score=0.1500），相对满分损失 5.85 分
  - [分项加权损失] 性价比分 0.8290（weights.value_score=0.2500），相对满分损失 4.28 分
  - [回避项命中] 命中回避项「连锁」，按规则每条扣 0.20 规则分
  - [模型重排未覆盖] 未进入 rerank_pool Top-20，无本地大模型重排分，llm_score 记 0
- **对应评分规则依据**
  - `weights.taste_sim` = `0.4` → 口味匹配分 0.1685 × 归一化权重 0.4000 × 100
  - `weights.value_score` = `0.25` → 性价比分 0.8290 × 归一化权重 0.2500 × 100
  - `weights.rule_score` = `0.15` → 规则命中分 0.6100 × 归一化权重 0.1500 × 100
  - `weights.llm_score` = `0.2` → 本地大模型重排分 0.0000 × 归一化权重 0.2000 × 100
  - `thresholds.min_taste_sim` = `0.1` → taste_sim 0.1685 VS min_taste_sim=0.1，达标
  - `thresholds.min_value_score` = `0.55` → value_score 0.8290 VS min_value_score=0.55，达标
  - `thresholds.high_value_label` = `0.55` → 标签/附加阈值 high_value_label=0.55
  - `thresholds.high_taste_label` = `0.35` → 标签/附加阈值 high_taste_label=0.35
  - `hard_filters.max_avg_price` = `60` → 硬过滤条件，本店已通过
  - `hard_filters.exclude_tags` = `['高端宴请']` → 硬过滤条件，本店已通过
  - `hard_filters.districts_allowlist` = `[]` → 未启用
  - `embed.method / embed.dim / embed.seed` = `tfidf_svd / 64 / 42` → 实际嵌入后端 tfidf_svd(char_wb2-4, dim=49, seed=42)
  - `llm.enabled / llm.model / llm.base_url` = `True / qwen3.5:9b / http://127.0.0.1:11434` → 本地大模型通道 ollama/qwen3.5:9b @ http://127.0.0.1:11434（ok），模型产出原样落盘
  - `rerank_pool / topk` = `20 / 12` → 重排候选池大小 / 榜单长度
  - `taste_profile.budget_max / price_sweet_spot` = `60 / 18` → value_score() 的预算上限与甜点价参数
  - `taste_profile.require_high_value / require_high_taste` = `True / False` → 为真时把 high_value_label / high_taste_label 升级为筛选门槛；上方 thresholds 已列出生效后的值
  - `total_score 计算式` = `100 × (0.4000×0.1685 + 0.2500×0.8290 + 0.1500×0.6100 + 0.2000×0.0000) = 36.61` → 总分 = 100 × Σ(归一化权重 × 分项得分)

## 三、筛选阈值与权重调整说明

- 权重来自 `scoring_rules.json` 的 `weights`，自动归一化后参与总分；替换该文件即可调整权重。
- 筛选阈值来自 `thresholds`：`min_taste_sim` / `min_value_score` 为硬门槛，`high_taste_label` / `high_value_label` 为推荐标签，另支持可选 `min_total_score` / `min_rule_score`。
- 口味偏好中的 `require_high_value` / `require_high_taste` 为真时，会把标签阈值升级为硬门槛；本次升级项：{"min_value_score": 0.55}，原始阈值见 `output/taste_match_meta.json` 的 `thresholds_raw`。
- 阈值在本流程中真正参与筛选：榜单只从 `qualified=true` 的店铺中按总分排序产生；`failed_gates` 逐条记录未达标门槛。
- 本次 `threshold_relaxed` = True（若为 True 表示通过阈值的店铺数不足 topk，榜单未被补足，宁缺毋滥）。

## 四、本地大模型原始输出（原样）

以下内容为本地开源大模型 `qwen3.5:9b` 原始输出，未经任何编辑；按模型返回顺序原样呈现，不改写、不润色、不优化、不美化、不补全、不重新组织，不加省略号、不截断长理由、不替换为摘要、不与第二节「关键匹配理由」合并。

| 门店 id | 门店名称 | score（原始 0-10） | reason（原始措辞） |
|---|---|---:|---|
| HY010 | 红鼻子卤粉 | 7.2 | 社区老字号卤香浓郁性价比高，但人均未知且环境可能嘈杂。 |
| HY009 | 姐妹卤粉 | 7.0 | 社区老店卤味正宗，源自桂林改良，符合本地人日常口味。 |
| HY001 | 华新胖子鱼粉(衡阳总店) | 9.8 | 华新胖子鱼粉完美契合鲜辣浓汤与现杀活鱼，老字号口碑极佳。 |
| HY008 | 少凤卤粉 | 7.5 | 卤香浓郁入味，社区老店风格，适合喜欢干拌卤粉的食客。 |
| HY013 | 周笑爷鸡汤米粉 | 6.0 | 鸡汤粉汤底清亮偏清淡，虽为老字号但辣度与浓汤感不足。 |
| HY004 | 板桥鱼粉 | 8.5 | 板桥鱼粉活鱼现杀鲜辣入味，符合市井早餐氛围与口味偏好。 |
| HY023 | 罗记鱼粉 | 9.2 | 活鱼现杀浓汤鲜辣，社区老店人气旺，完美契合本地人早餐偏好。 |
| HY015 | 贺氏筒子骨头鲜粉 | 8.8 | 二十多年筒骨老店，汤底醇厚骨髓香，市井氛围浓厚且亲民。 |
| HY002 | 母记渣江米粉 | 8.5 | 渣江古法米粉劲道爽滑，虽汤底清淡但本味纯正，老字号口碑佳。 |
| HY012 | 和平粉店 | 7.8 | 街坊日常碎肉粉清鲜家常，符合早餐习惯，但风味略显平淡。 |
| HY005 | 西湖鱼粉 | 7.5 | 鱼肉大块汤鲜，但描述未明确提及活鱼现杀与市井老店氛围。 |
| HY050 | 世代珍汤 | 6.5 | 码子丰富汤厚，但缺乏对活鱼或浓汤特色的具体描述，契合度稍逊。 |
| HY007 | 紫竹林卤粉 | 9.2 | 老字号卤香浓郁，米粉爽滑入味，市井价格亲民，完美契合偏好。 |
| HY016 | 万氏筒子骨头 | 8.5 | 筒子骨汤底醇厚浓香，骨肉扎实，符合本地人爱喝浓汤的习惯。 |
| HY046 | 李字号臭豆腐 | 7.8 | 三十年老字号小吃，外酥里嫩香辣可口，是市井早餐的绝佳搭配。 |
| HY014 | 凌云炒码粉 | 7.5 | 干拌炒码锅气十足，虽非浓汤但风味地道，适合重口味食客。 |
| HY006 | 彭海军鱼粉 | 9.0 | 现杀鱼肉大块无腥，汤浓味鲜，入围必吃榜的街头烟火小店首选。 |
| HY018 | 生汆记 | 6.5 | 汤底清爽鲜甜偏清淡，虽为粉三绝之一但不符合偏爱浓辣口味。 |
| HY017 | 紫巾米粉 | 9.2 | 老牌筒骨粉汤浓味鲜，米粉爽滑，市井烟火气足，性价比极高。 |
| HY055 | 解放路胖子卤菜 | 8.5 | 陈年老卤卤香浓郁，夜宵地道，虽非鱼粉但契合本地重口味偏好。 |

## 五、可复现性与已知限制

- 复现命令：`python code/taste_match.py --profile code/config/taste_profile.json --rules code/config/scoring_rules.json --data data/processed/food_dataset.json`
- 环境变量与生效配置记录在 `output/taste_match_meta.json`；嵌入模型持久化在 `output/taste_match_embedding.pkl`；seed=42。
- 口味相似度在候选集内做 min-max 归一化属打分算法层，原始余弦保留在 `taste_sim_raw`；不改动模型文件与模型输出。
- 价格缺失未猜值，性价比按中性 0.45 处理并标注；「单品一碗价」口径未换算，性价比分可能偏高。
- 本流程不新增网页采集；待筛选店铺资料来自前序已核实、已脱敏的结构化数据集，来源见每条 `source_urls`。

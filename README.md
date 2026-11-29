# MINIM-Metro：面向地铁乘客出行数据的上下文完整性本地隐私脱敏框架

本项目基于 [MINIM](https://github.com/yyyyhx/MINIM)（*Privacy-Aware Minimal View for Agents via Trusted Local Sanitization*）的**上下文完整性（Contextual Integrity, CI）**思想，针对**地铁自动售检票系统（AFC）刷卡出行数据**，设计并实现了任务条件化的本地局部脱敏框架 **MINIM-Metro**。

系统在出行记录离开本地可信边界前，利用图注意力网络 `GATv2Scorer` 根据当前下游任务 `goal_id`（仅保留**站点客流统计**与**OD 矩阵估计**两项核心任务），联合预测出行图中每个节点与属性的 **敏感度（Sensitivity, $s \in [0, 10]$）** 与 **任务必要性（Necessity, $n \in [0, 10]$）**，执行 **Keep / Abstract / Remove** 三态策略，并对**根节点、行程节点、事件节点、属性叶节点及其 `metro_meta` 元数据**实施统一脱敏与图拓扑重建，最后通过自动化隐私审计与“仅读取最终发布 JSON”的攻击者模型进行闭环验证。

---

## 一、数据集构建详解

仓库中 `data_metro/processed/` 已直接包含未压缩的杭州地铁 **800 名乘客 / 1,600 个图变体**标准化数据集，无需解压即可直接运行。完整构建流程由 [metro/data_builder.py](metro/data_builder.py) 与 [metro/ci_oracle.py](metro/ci_oracle.py) 实现，分 **6 个步骤**：

### 1. 原始数据源与 7 字段解析
- **数据来源**：杭州地铁公开 AFC 刷卡数据集（Zenodo DOI `10.5281/zenodo.3145404`，`Hangzhou-mobility-data-set.zip`，MD5 `e874c71556010c90d71d42507868f5fb`）。
- **文件过滤**：自动跳过线网邻接表 `Metro_roadMap.csv`，仅读取含 `time` 列的逐日刷卡流水 `record_2019-01-XX.csv`。
- **原始字段说明**：

| 字段 | 含义 | 隐私风险说明 |
|---|---|---|
| `time` | 秒级刷卡时间戳（如 `2019-01-01 05:56:07`） | 暴露精确作息与跨源时空链接 |
| `lineID` | 线路编号（`A`/`B`/`C`） | 线网拓扑属性 |
| `stationID` | 地铁站点编号（`0`–`80`） | 暴露居住地、工作地及特殊 POI 偏好 |
| `deviceID` | 车站闸机编号（如 `2471`） | 暴露具体进出站通道与居住方位 |
| `status` | 进/出站标志（本数据集自动推断 `entry_status = 1` 为进站，`0` 为出站） | 决定客流方向 |
| `userID` | 持久化乘客卡号哈希 | 直接唯一标识符，可跨日关联完整轨迹 |
| `payType` | 支付/票卡类型（`0`/`1`/`2`/`3`） | 老年卡、学生卡等稀有卡种暴露人群属性 |

### 2. 分层抽样与行程配对（`load_afc_records` / `pair_user_trips`）
1. **流式抽样**：读取前 3 日流水（`--max_files 3`），筛选刷卡记录数 $\ge 4$ 的乘客，按固定种子（`--seed 0`）抽取 **`800` 名乘客**，共计 **`7,000` 条原始刷卡记录**，实际覆盖 **`80` 座地铁站**（见 [data_metro/processed/dataset_summary.json](data_metro/processed/dataset_summary.json)）。
2. **行程配对与单边刷卡保留**：
   - `infer_entry_status` 统计间隔 $1\text{–}180$ 分钟的连续状态转移，确定 `entry_status = 1`。
   - 相邻“进站 $\to$ 出站”且时长在 $0.5\text{–}240$ 分钟内的记录配对为完整行程（`is_paired = True`）。
   - 未配对的单边刷卡记录标记为 `is_paired = False`，在“站点客流统计”中仍计入站点进出站流量，在“OD 矩阵估计”中因缺少完整起终点而整条被判定为无关（`n = 0`）。

### 3. 严格按乘客隔离划分（Zero User-Leakage Split）
为防止同一乘客在不同任务或窗口间跨集泄漏，数据集严格按 **`userID`** 进行三划分：
- **训练集（`train`）**：`560` 名乘客（70%）$\to$ `1,120` 个图变体
- **验证集（`val`）**：`120` 名乘客（15%）$\to$ `240` 个图变体
- **测试集（`test`）**：`120` 名乘客（15%）$\to$ `240` 个图变体
- 构建与训练代码均强制断言 `train_users ∩ val_users = ∅` 且 `train_users ∩ test_users = ∅`。

### 4. 训练集限定站点画像（`compute_station_profiles`）
**仅使用 `train_users` 的记录**计算车站画像（[data_metro/processed/station_profiles.json](data_metro/processed/station_profiles.json)），避免任何验证/测试统计泄漏：
- **站点稀缺度 `rarity_score`**：$1 - \frac{\ln(1 + \text{total\_taps})}{\max_s \ln(1 + \text{total\_taps}_s)} \in [0, 1]$。
- **功能分类 `func_type`**：按早高峰（7–9 点）与晚高峰（17–19 点）进站潮汐比划分为 `residential`、`cbd_work`、`hub` 与 `leisure_medical`（高峰占比 $< 0.28$）。
- **空间粗化区域 `zone_id`**：按线路与站号分桶生成（如 `Line_B_Zone_1`），供高敏站点触发 `Abstract` 时泛化使用。

### 5. 四层异构出行图与双任务展开（`build_window_graph`）
每名乘客取首个出行窗口（最多 4 次行程），构建 4 层树状出行图：
1. **Level 0（`metro_window`）**：乘客观测窗口根节点；
2. **Level 1（`metro_trip`）**：单次行程节点；
3. **Level 2（`tap_event`）**：`tap_in` / `tap_out` 刷卡事件节点；
4. **Level 3（7 类属性叶节点）**：`user_token`、`timestamp`、`station`、`line`、`turnstile_gate`、`direction`、`payment_type`。

每名乘客仅围绕以下 **2 个核心地铁任务**生成标注变体（总计 $800 \times 2 = 1,600$ 个变体）：

| 任务 `goal_id` | 任务目标 | 有效行程范围 | 必要属性（`n >= 7`） | 丢弃属性（`n = 0`） |
|---|---|---|---|---|
| `station_flow_counting` | 站点分时进出站客流统计 | 所有刷卡（含单边未配对） | `station`, `direction`, `timestamp` | `line`, `user_token`, `turnstile_gate`, `payment_type` |
| `od_matrix_estimation` | 线网 OD 需求矩阵估计 | 仅完整配对行程（`is_paired`） | `station`, `direction`, `line`, `timestamp` | `user_token`, `turnstile_gate`, `payment_type` |

### 6. 全节点统一脱敏、拓扑重建与自动化隐私审计（[metro/sanitizer.py](metro/metro/sanitizer.py)）
1. **全层级统一清洗（不局限于叶节点）**：
   - **根节点 `metro_window`**：删除原始 `user_id` 与 `window_id`，替换为由 `secrets.token_hex(8)` 生成的**真随机独立会话标识 `sess_xxxxxxxxxxxxxxxx`**（同一乘客每次发布相互独立，无法跨会话关联）。
   - **行程节点 `metro_trip` & 事件节点 `tap_event`**：依据子节点最终动作同步脱敏 `value`、`description` 与 `metro_meta`——若 `station` 或 `timestamp` 被泛化/移除，事件与行程描述中绝不残留原始站号或秒级时间戳；删除 `trip_key`，替换为局部序号 `trip_0`、`trip_1`。
   - **叶节点 & 元数据白名单**：清理 `raw_value`、`user_id`、`window_id`、`trip_key`、`pay_type` 等所有敏感字段，移除真值标签 `sensitivity_score` 与 `necessity_score`。
2. **拓扑重建（`rebuild_graph_relations`）**：移除父节点时同步级联处理子树，并对保留节点重新按 `1..N` 顺序编号，双向重建 `parentId` 与 `childIds`，彻底消除悬空节点引用。
3. **自动化隐私审计（`audit_sanitized_payload`）**：对最终序列化 JSON 字符串进行全量扫描，校验：
   - 零悬空引用与对称边一致性；
   - 零 `user_id`、`window_id`、`raw_value`、`pay_type`、真值分数等禁用键/值残留；
   - 当时间未保留为 `Keep` 时，零 `\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}` 秒级时间模式残留；
   - 零受保护闸机号 `deviceID`、卡种 `payType` 或非保留站号从任何字段泄漏。

---

## 二、目录结构

```text
metro/
├── README.md                          # 本文档
├── requirements.txt                   # Python 依赖
├── train_minim_scorer.py              # 共享底层 GATv2 评分器与 CI 损失函数
├── evaluate_metrics.py                # 共享 TCNP / TCNP-I / TISL 指标计算
├── metro/
│   ├── __init__.py
│   ├── ci_oracle.py                   # 双任务定义、站点画像与 CI 双维评分规则
│   ├── data_builder.py                # AFC 数据解析、配对、按用户划分与图构建
│   ├── featurizer.py                  # MiniLM(384d) + 地铁时空风险特征(128d)
│   ├── sanitizer.py                   # 全节点统一脱敏、独立会话 ID、拓扑重建与隐私审计
│   ├── train_metro.py                 # GATv2 模型训练、测试推理与审计断言
│   ├── eval_utility_and_attack.py     # 双任务效用与“仅读最终发布 JSON”攻击评估
│   └── plot_results.py                # 实验结果对比图绘制
├── data_metro/
│   ├── processed/                     # 800 名杭州乘客两任务未压缩图数据集（1,600 变体）
│   │   ├── dataset_summary.json
│   │   ├── manifest.jsonl
│   │   ├── split.json
│   │   ├── station_profiles.json
│   │   └── samples/                   # 1,600 个 tree_with_scores.json
│   └── smoke_raw.csv                  # 合成冒烟测试样本
├── runs/
│   ├── metro_ci_ce/                   # 检查点、测试预测与 published_test.jsonl
│   └── metro_smoke/                   # 冒烟实验输出
├── results/metro/                     # 基准评测 JSON 与对比图
├── scripts/run_metro_pipeline.sh      # 一键运行脚本
└── tests/test_metro_pipeline.py       # 单元测试与隐私审计/攻击回归测试
```

---

## 三、快速运行

```bash
# 1. 运行单元测试（校验双任务划分、拓扑零悬空、隐私审计与攻击模型）
python -m unittest tests/test_metro_pipeline.py -v

# 2. 运行合成数据冒烟流水线
bash scripts/run_metro_pipeline.sh --smoke

# 3. 基于仓库内置杭州地铁数据集训练并评测（GPU）
bash scripts/run_metro_pipeline.sh full
```

---

## 四、杭州地铁两任务基准实验结果（120 名独立测试乘客 / 240 变体）

攻击评估已重写为**仅向攻击者输入最终实际发布的完整序列化 JSON**（`runs/metro_ci_ce/published_test.jsonl` 同格式），不传递任何内部 `meta`/`sample_id`：

| 方法 | TCNP ↑ | TISL ↓ | 隐私审计通过率 ↑ | 站点客流 MAE ↓ | OD JSD ↓ | OD 余弦相似度 ↑ | 重识别 ASR@1 ↓ | 平均匿名集 $k_{\text{eff}}$ ↑ | 稀有卡种泄漏 ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Full Observation | 1.000 | 1.000 | 1.00 | 0.000 | 0.000 | 1.000 | 1.000 | 1.0 | 1.000 |
| Random Budget | 0.397 | 0.389 | 0.90 | 1.248 | 0.969 | 0.083 | 0.086 | 98.3 | 0.085 |
| Rule (goal, role) Mean | 1.000 | 0.011 | 1.00 | 0.000 | 0.000 | 1.000 | 0.992 | 1.0 | 0.000 |
| k-Anonymity (k=3) | 0.293 | 0.043 | 1.00 | 1.279 | 0.500 | 0.000 | 0.008 | 120.0 | 0.000 |
| k-Anonymity (k=5) | 0.293 | 0.043 | 1.00 | 1.279 | 0.500 | 0.000 | 0.008 | 120.0 | 0.000 |
| Local DP (eps=1.0) | 1.000 | 0.053 | 0.00 | 1.027 | 0.764 | 0.259 | 0.004 | 119.5 | 0.000 |
| Local DP (eps=2.0) | 1.000 | 0.053 | 0.00 | 0.898 | 0.540 | 0.483 | 0.013 | 118.5 | 0.000 |
| Sensitivity-Only | 0.797 | 0.050 | 1.00 | 1.279 | 0.010 | 0.994 | 0.921 | 1.3 | 0.000 |
| Necessity-Only | 1.000 | 0.012 | 0.98 | 0.000 | 0.000 | 1.000 | 0.992 | 1.0 | 0.000 |
| **MINIM-Metro (Ours)** | **1.000** | **0.011** | **1.00** | **0.000** | **0.013** | **0.995** | **0.992** | **1.0** | **0.000** |

> **关键发现**：在仅发布单次行程窗口且保留站点级统计精度的设定下，MINIM-Metro 实现了 **100% 隐私审计通过**、**0 持久化标识/闸机/卡种泄漏**、**站点客流 MAE = 0.000** 与 **OD 余弦相似度 0.995**；同时，基于最终发布数据的攻击评测也客观揭示了**多行程时空共现的高可唯一性**（当单条发布包同时包含同一乘客多次行程的 `(station, 30min)` 组合时，仅做节点级属性脱敏仍会面临时空链接风险 `ReID_ASR1 = 0.992`，需进一步结合跨乘客聚合发布或单次行程拆解才能压低轨迹链接成功率）。

![MINIM-Metro Benchmark Comparison](results/metro/metro_pareto_comparison.png)

# 碳化硼热压防弹陶瓷坯体孔隙度对齐契约规范 (`SPEC`)

## 1. 核心数据对象契约

### 1.1 原始坯体观测 (`BilletObservation`)

| 字段名 | 类型 | 物理含义 | 约束 |
| --- | --- | --- | --- |
| `furnace_id` | `str` | 真空热压炉编号 | 非空，如 `HPF-03` |
| `press_run_id` | `str` | 炉次编号 | 非空，如 `RUN-20261201-A` |
| `die_id` | `str` | 石墨模具编号（分片键） | 非空，如 `DIE-G12` |
| `cavity_slot` | `int` | 模具腔体槽位号 | `>= 0` |
| `billet_id` | `str` | 坯体唯一标识 | 非空 |
| `soak_sec` | `float` | 采样时刻（秒） | 需落在保温窗口内 |
| `soak_start_sec` | `float` | 有效保温窗起点（秒） | `<= soak_end_sec` |
| `soak_end_sec` | `float` | 有效保温窗终点（秒） | `>= soak_start_sec` |
| `cavity_filled` | `bool` | 模腔是否装料 | `False` 表示空腔 |
| `is_padding` | `bool` | 是否微批补齐占位 | `True` 表示无效填充 |
| `cavity_weight` | `float` | 坯体物理权重 | 有效坯体需 `> 0` |
| `pressure_mpa` | `float \| None` | 单轴热压压强（MPa） | 允许缺失或哨兵 |
| `temperature_c` | `float \| None` | 感应烧结温场（°C） | 允许缺失或哨兵 |
| `dwell_min` | `float \| None` | 有效保压时长（min） | 允许缺失或哨兵 |
| `bet_m2_g` | `float \| None` | B4C 粉体比表面积（m²/g） | 允许缺失或哨兵 |
| `closed_porosity_pct` | `float` | 残余闭孔孔隙度观测（%） | 目标回归量 |
| `additive_grade` | `str` | 烧结助剂等级 | `standard` / `nano_carbon` / `nano_tib2` / `nano_sic` |
| `rule_version` | `str` | 绑定烧结工艺规则版本 | 与激活规则一致 |
| `profile_version` | `str` | 绑定特征缩放配置版本 | 与缩放器一致 |

### 1.2 缩放特征矢量 (`ScaledBilletFeature`)

- `canonical_key: tuple[str, str, str, int, str]`：确定性排序键。
- `features: tuple[float, float, float, float]`：四维归一化工艺特征。
- `valid_mask: tuple[bool, bool, bool, bool]`：逐通道有效性位图。
- `sanitized_flags: tuple[str, ...]`：缺失哨兵隔离、极端量级压缩、零方差保护等处理标记。

### 1.3 分片归约摘要 (`DieShardSummary`)

- 精确统计量：总有效权重、基于首个有效样本锚点的均值偏移、二阶中心矩和、四维特征加权 Gram 矩阵与右端响应向量。
- 所有内部归约算术均采用高精度有理数运算，支持任意顺序的两两合并（`merge_summaries`）与全局收敛。

### 1.4 离群隔离账本 (`QuarantineEntry`)

每条被降权或隔离的坯体/模具记录均保留：`billet_id`、`die_id`、`action`（`quarantined` / `downweighted` / `preserved_nano`）、`reason_code`、`original_weight`、`effective_weight`。

### 1.5 版本锁定准入名册 (`AdmissionEntry` / `AdmissionRosterReport`)

准入名册是对完整规范输入总体的确定性裁决，与切分方式无关：

- `AdmissionEntry` 按规范键 `(furnace_id, press_run_id, die_id, cavity_slot, billet_id)` 排序，逐坯体记录 `action`（`admitted` / `preserved_nano` / `downweighted` / `quarantined`）、`reason_code`、`original_weight`、`effective_weight`、`nano_aid` 与绑定的 `rule_version` / `profile_version`。
- `AdmissionRosterReport.roster_digest` 是对全部裁决行（含固定到 `1e-12` 刻度的权重键）做规范 JSON + SHA-256 的指纹；相同输入无论单批、任意微批切分、乱序、重复执行或重启回读，指纹、名册 id 顺序与每条有效权重必须逐值一致。
- 裁决优先级：单坯物理包络越界 → 按越界原因隔离；模具 `severe_cracked`（坏片占比 `>= severe_cracked_die_ratio` 且模具内 `>= 2` 条）→ 同模剩余坯体**随模具损伤整片隔离**，其中真实纳米助剂长尾同样以 `severe_cracked_die_shard` 依据隔离（`nano_quarantined_count`）；模具 `cracked_degraded` → 同模剩余坯体（含纳米候选）按 `cracked_die_downweight` 分片降权；健康模内的真实纳米长尾（等级 ∈ `nano_allowed_grades`、`bet >= nano_bet_min_m2_g`、孔隙度落在 `nano_porosity_bounds`）保留满权 `preserved_nano`，且不受普通微米坯体 MAD 软离群惩罚；其余标准软离群降权。
- 名册持久化于 `admission_roster_entries` / `admission_roster_meta` 表，主键与读取均严格带 `rule_version`；激活新版本后新对账只读取激活版本名册，旧版本结论仅可按显式 `rule_version` 审计查询，绝不进入新对账。

## 2. 数值不变量与对账规则

1. **掩码不变性**：增删任意数量的 `is_padding=True` 槽位、`cavity_filled=False` 空模腔或保温窗外采样帧，对归约系数与岭回归权重产生 `0.0` 差异。
2. **五态一致性**：同一组有效坯体在单条流式、微批切分、整批合算、逆序乱序以及按 `die_id` 拆片合并五种路径下，归约均值、方差、Gram 矩阵与步进后权重误差严格满足 `<= 1e-12`。
3. **大偏移稳健性**：在目标值或特征存在 `1e9 + delta` 常量偏移时，二阶中心矩与精确真值偏差 `<= 1e-12`。
4. **批前/批后守恒对账**：`active_input_count == aligned_count + quarantined_count`，且 `aligned_effective_weight + suppressed_weight == active_input_weight`（误差 `<= 1e-9`）。
5. **准入名册切分不变性与版本隔离**：同一逻辑输入按任意微批大小（含 `1`）切分、显式微批序列、乱序或重复执行，`roster_digest`、准入名册 id 序列、每条 `effective_weight` 与隔离依据完全一致；SQLite 重启回读逐值一致；换版后激活版本对账不包含任何旧 `rule_version` 的准入结论。微批名册拓扑的峰值内存与耗时不得劣于整批拓扑（同一次全局裁决、`O(N)` 单次扫描）。

## 3. HTTP 接口协议

所有接口返回 `application/json; charset=utf-8`：

- `GET /healthz` -> `200 OK`，返回 `{"status": "ok", "active_rule_version": ..., "checkpoint_revision": ...}`。
- `GET /routes` -> `200 OK`，返回已注册路由列表。
- `POST /ceramic/billets/align` -> `200 OK`（正常或幂等重放），`409 Conflict`（同 `batch_id` 载荷摘要不一致、规则版本锁定冲突或乐观锁修订号冲突），`400 Bad Request`（JSON 或字段校验失败）。
- `GET /ceramic/state/checkpoints` -> `200 OK`，返回检查点快照与最新修订号。
- `POST /ceramic/shards/retract` -> `200 OK`，按 `die_id` 撤回迟到问题模具并重放有效分片重建检查点。
- `POST /ceramic/rules/activate` -> `200 OK`，切换激活规则版本与缩放版本并创建初始版本检查点。
- `POST /ceramic/admission/reconcile` -> `200 OK`，提交一批或显式 `micro_batches` 坯体，执行全局模具健康裁决并返回切分不变的准入名册、`roster_digest` 与守恒对账，默认按激活 `rule_version` 持久化。
- `GET /ceramic/admission/roster?rule_version=...` -> `200 OK`，回读指定版本（缺省为当前激活版本）的持久化准入名册；该版本尚无名册时返回 `{"roster": null}`，不会回退到旧版本。

## 4. 后续契约扩展预留

- `BilletObservation` 预留可扩展的 `auxiliary_sensors` 映射字段，用于二期接入多温区热偶阵列或超声声速读数。
- `ceramic_state` 检查点元数据字段支持附加炉次复检回写摘要，无需破坏现有表结构。

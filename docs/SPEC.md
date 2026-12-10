# 接口与行为规格说明书 (`SPEC.md`)

## 1. 数据契约与数值不变量

### 1.1 候选航段输入 (`LegCandidate`)
| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `voyage_id` | `str` | 极地补给航次编号 |
| `leg_seq` | `int` | 航次内航段序号 |
| `vessel_id` | `str` | 破冰护航船或补给船标识 |
| `corridor` | `str` | 冰区航道分区名称（如 `ross_east`、`prydz_bay`） |
| `observed_ts` | `int` | 海冰遥测观测 Unix 时间戳（秒） |
| `ice_resistance_kpa` | `float` | 实测冰厚阻力（允许带 `1e9` 量级高基线偏置） |
| `hull_class_score` | `float` | 船体抗冰等级与航段匹配度 |
| `available_tonnage` | `float` | 可用补给装载吨位（`<= 0` 触发零舱位掩码） |
| `floe_drift_kpa` | `float` | 浮冰漂移挤压力（超过规则上限触发离群隔离） |
| `raw_rank_logit` | `float` | 初始编队拼配排序分（支持 `[-1500, +1500]` 极端量级） |
| `target_priority` | `float` | 科考站补给优先级目标值 |
| `ice_locked` | `bool` | 是否处于封冻禁航状态 |
| `is_padding` | `bool` | 是否为微批对齐填充占位项 |

### 1.2 批不变与数值精度不变量
1. **五态等价不变量**：同一组候选航段以逐条（batch=1）、微批（batch=3/4）、全量合批、随机乱序、多路分片五种方式送入流水线后，最终航道均值、方差、排序权重与更新后的四维特征权重最大绝对偏差严格小于 `1e-12`。
2. **掩码零贡献不变量**：向有效候选批中追加任意数量的填充项、封冻禁航项或零舱位项，有效样本数、均值、方差、有效权重分布及梯度更新结果必须完全不变。
3. **高基线抗抵消不变量**：冰厚阻力围绕 `1e9` 波动 `1e-3 ~ 1e1` 时，中心化标准差与理论值相对误差小于 `1e-9`，不得出现负方差或有效数字塌缩。
4. **极端排序分稳定性不变量**：`raw_rank_logit` 在 `[-1500.0, +1500.0]` 范围波动时，归一权重严格为有限值且落在 `[0.0, 1.0]`，存在有效样本时权重和误差小于 `1e-12`。
5. **因果水位不变量**：所有 `observed_ts > rule.watermark_ts` 的样本在接入阶段即被隔离拦截，不进入后续任何数值归约或权重更新。
6. **幂等、撤回与版本隔离不变量**：相同 `batch_key` 重放不会重复累积；已提交批次撤回后状态精确还原；规则版本回滚会立即清空旧版本未提交的微批梯度累积器。

## 2. CLI 子命令规格

| 命令 | 参数 | 输出 |
| --- | --- | --- |
| `python3 -m icebreak_pair_accum.cli demo` | `--db`（默认内存）, `--seed` | JSON 诊断摘要（规则版本、五态最大偏差、隔离计数、水位、检查点摘要） |
| `python3 -m icebreak_pair_accum.cli bench` | `--items`, `--batches`, `--seed` | JSON 基准报告（总条目、吞吐量、P95 延迟、`tracemalloc` 峰值与每项字节数） |
| `python3 -m icebreak_pair_accum.cli fault-replay` | `--seed` | JSON 对拍与故障回放报告（五态误差、填充误差、乐观锁冲突、幂等重放、撤回与回滚隔离校验） |
| `python3 -m icebreak_pair_accum.cli serve` | `--host`, `--port`, `--db` | 启动 HTTP 服务 |

## 3. HTTP API 规格

- `GET /healthz` → `200 OK`
  - 返回 `{"status": "ok", "service": "icebreak_pair_accum", "active_epoch": "...", "checkpoint_digest": "..."}`
- `GET /routes` → `200 OK`
  - 返回所有可用方法与路径列表。
- `POST /api/v1/polar/convoys` → `200 OK`（重复 `batch_key` 返回 `idempotent_replay: true`；参数错误返回 `400`；版本冲突返回 `409`）
  - 请求体：`{"batch_key": "...", "legs": [...], "flush": true}`
  - 响应体：包含接入统计、浮冰隔离统计、航道归约结果、权重更新状态与检查点摘要。
- `GET /api/v1/polar/state` → `200 OK`
  - 返回当前生效规则、排序权重向量、待提交微批计数、各航道累计状态与最新检查点。
- `GET /api/v1/polar/audit` → `200 OK`
  - 返回提交记录列表、撤回记录与规则版本历史。
- `POST /api/v1/polar/rollback` → `200 OK`（目标版本不存在返回 `404`）
  - 请求体：`{"target_epoch_id": "...", "reason": "..."}`
  - 响应体：回滚后的生效规则、被清理的旧版本未提交梯度计数与新状态摘要。

## 4. 存储表结构 (`polar_epoch_store`)

1. `polar_epochs`：记录冰级规则版本、版本号、水位、冰厚基线、漂移上限、温度、学习率、范数限幅、衰减率、激活标志及扩展字段（`mode`、`parent_epoch_id`）。
2. `convoy_commits`：以 `batch_key` 为主键记录所属 `epoch_id`、批次指纹、有效与隔离计数、撤回标记与撤回原因。
3. `escort_checkpoints`：记录检查点修订号 `revision`、关联 `epoch_id`、步数、权重向量 JSON、航道摘要 JSON 与 SHA-256 摘要值。

## 5. 后续扩展兼容约定

- `POST /api/v1/polar/convoys` 支持可选 `packing_mode`（`corridor_isolated` 默认；`mixed` 保留旧混批语义），在单条幂等提交内按航道逻辑隔离归约并输出逐道名次与隔离台账，v1 未传入时默认 `corridor_isolated` 且数值结果与旧版完全一致。
- `escort_checkpoints` 已保留 `corridor_digest` 字段，可用于 Phase-2 增量对账快照比对与异常分片自适应降权审计。

### 5.1 动态混合微批拼装契约（已实现）

1. **拼批方式**：`corridor_isolated` 把一次提交在逻辑上切为按航道的独立整批，逐道独立归约后以定标整数结合/交换律关联合并；不产生额外提交记录、不增加优化器步数。`mixed` 保留单桶混批，两种模式的航道统计与排序权重位级一致。
2. **名次输出**：响应体 `corridor_rankings` 按航道给出确定性名次（权重降序、规范键兜底排序），有效行权重和恒为 `1.0`；掩码、封冻、填充、零舱位与浮冰离群行 `rank=0`、权重 `0.0`，不占用名次。
3. **隔离台账**：响应体 `isolation` 给出未来水位拦截、掩码（含 `ice_locked_corridor`/`padding_slot`/`zero_tonnage` 等明细）、浮冰隔离的总量与逐道分解，计数均派生自接入裁决结果，与拼批布局无关。
4. **对账不变量**：中断续跑（同库重开）、乱序分片、同 `batch_key` 重放均对账一致；重放返回 `idempotent_replay: true` 且不新增 `convoy_commits` 记录，撤回仅回退有效贡献并保留隔离审计计数。
5. **资源约束**：核心归约耗时与 v1 持平（名次/台账组装为唯一新增开销），峰值内存随批规模线性有界，不保留二次方历史缓存。

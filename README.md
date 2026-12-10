> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# 极地科考破冰补给船期拼配微批梯度累积与批不变服务 (`icebreak_pair_accum`)

面向极地科考破冰护航与补给船期拼配排序场景的纯 Python 3.11 标准库后端工程。系统围绕多护航编队候选船期的接入过滤、高基线冰厚阻力中心化归一、五态批不变分片归约、浮冰漂移异常隔离、微批梯度累积以及 SQLite WAL 冰级规则版本持久化，确保逐条流式、微批、合批、乱序与多分片执行结果保持数值一致。

## 本地运行与测试

项目仅使用 Python 3.11 标准库，无需安装任何第三方依赖，可直接运行单元测试与命令行工具：

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
pytest -q
```

常用 CLI 子命令：

```bash
# 运行极地科考船期拼配演示流程，输出结构化 JSON 诊断摘要
PYTHONPATH=src python3 -m icebreak_pair_accum.cli demo

# 运行吞吐、P95 延迟与 tracemalloc 线性内存基准测试
PYTHONPATH=src python3 -m icebreak_pair_accum.cli bench --items 600 --batches 6

# 运行五态批不变对拍与并发版本冲突、迟到船期撤回、回滚隔离演练
PYTHONPATH=src python3 -m icebreak_pair_accum.cli fault-replay

# 启动内置 HTTP API 服务
PYTHONPATH=src python3 -m icebreak_pair_accum.cli serve --host 127.0.0.1 --port 8000
```

## 架构与核心模块

系统采用严格有向无环依赖（DAG）划分 7 个独立业务子包，所有跨模块调用仅通过各子包的 `schemas.py`、`facade.py` 与 `__init__.py` 公开门面进行，并由顶层 `workflow.py` 编排：

1. `packice_leg_intake`：极地冰区航段与破冰补给船期候选批接入、因果水位过滤、封冻禁航与空舱位掩码标记、规范排序。
2. `bucket_packing`（Phase-2）：多航道异长混批的拼批规划，单提交内按航道逻辑隔离，产出确定性逐道名次（`corridor_rankings`）与冰锁/填充/零舱位/浮冰隔离台账（`isolation`），支持 `corridor_isolated`（默认）与 `mixed` 两种 `packing_mode` 且结果位级一致。
3. `hull_escort_align`：高基线冰厚阻力与船体抗冰等级的锚点平移中心化归一、零方差与空航段桶保护、掩码记录零贡献隔离。
4. `convoy_rank_merge`：多护航编队候选拼配特征分片归约、基于规范键的成对补偿二叉树折叠与定标累加，保障逐条、微批、合批、乱序、分片五态精确一致，并支持迟到船期撤回。
5. `cargo_weight_step`：补给运力拼配排序权重的微批梯度累积、L2 范数限幅、衰减调度，以及冰级规则换版与回滚时的未提交累积器隔离。
6. `floe_drift_arbiter`：浮冰漂移封道异常监测、最大值平移防上下溢指数归一权重计算，以及离群航段零权重隔离。
7. `polar_epoch_store`：基于 SQLite WAL 模式的冰级拼配规则与检查点存储（`polar_epochs`、`convoy_commits`、`escort_checkpoints`），提供 `BEGIN IMMEDIATE` 乐观锁、幂等批次去重、迟到撤回与原子版本回滚。
8. `convoy_order_bench`：合成极地破冰船期生成器、五态批不变对拍验证器、故障回放器以及 `tracemalloc` O(N) 吞吐与内存基准。

## HTTP API 路由

内置 `http.server.ThreadingHTTPServer` 服务暴露以下接口（前缀 `/api/v1/polar/`）：

- `GET /healthz`：服务健康状态、当前生效冰级规则版本与检查点摘要。
- `GET /routes`：服务支持的所有 HTTP 路由清单。
- `POST /api/v1/polar/convoys`：提交极地科考破冰补给船期候选批，执行因果水位过滤、归一、裁决、拼批隔离归约与微批梯度累积提交，支持 `batch_key` 幂等重放与可选 `packing_mode`（默认 `corridor_isolated`），响应含逐道名次 `corridor_rankings` 与隔离台账 `isolation`。
- `GET /api/v1/polar/state`：查询当前生效规则版本、各航道归约摘要、排序权重向量与最新检查点。
- `GET /api/v1/polar/audit`：查询批次提交日志、浮冰隔离统计、撤回记录与规则变更历史。
- `POST /api/v1/polar/rollback`：按目标规则版本执行原子回滚，并同步隔离清空旧版本未提交梯度累积器。

## 后续演进接口预留

当前实现已在 `docs/DESIGN.md` 与 `docs/SPEC.md` 中预留以下平滑演进扩展点：

- ~~动态混合微批拼装对齐~~：已落地为 `bucket_packing` 子包，支持不同航段长度与可变填充率混合微批的无偏分片归约与逐道名次。
- 双版本影子回滚演练：支持在生产规则版本运行的同时以只读影子模式评估候选冰级权重并隔离回滚。
- 离群分片自适应降权与增量对账快照：支持按浮冰漂移波动动态调整分片可信度并定期生成紧凑对账摘要。

## 容器化运行（可选）

如需在容器环境中启动服务，可在项目根目录执行：

```bash
docker compose up -d --build
```

容器启动后会将服务映射至宿主机端口 `18472`（对应容器内 `8000` 端口）。

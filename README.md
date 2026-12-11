> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# 碳化硼热压防弹陶瓷坯体孔隙度微批分片聚合与数值对齐 (`b4c_pore_align`)

面向碳化硼（B4C）热压防弹陶瓷烧结工艺的纯 Python 3.11 标准库工程，负责将多石墨模具压制坯体的温度、单轴压强、保压时长与粉体比表面积观测，转化为残余闭孔孔隙度分片归约系数、版本锁定岭回归权重与离群隔离账本。

## 本机快速验证与 CLI 探测

本项目零第三方依赖，仅使用 Python 3.11 标准库，可直接在宿主机或裸镜像内秒级运行全量单测与命令行诊断：

```bash
# 运行标准库 unittest 全量回归（耗时 < 1s）
PYTHONPATH=src python3 -m unittest discover -s tests -v

# 如本机安装了 pytest，也可直接执行
pytest -q

# 运行端到端坯体微批对齐演示、吞吐基准与异常模次故障回放
PYTHONPATH=src python3 -m b4c_pore_align demo
PYTHONPATH=src python3 -m b4c_pore_align bench --billets 600 --micro-batch 16
PYTHONPATH=src python3 -m b4c_pore_align fault-replay
PYTHONPATH=src python3 -m b4c_pore_align roster-check
```

`roster-check` 用内置叙事夹具（重裂纹模 `DIE-CRACK` 内的纳米坯体 + 健康模 `DIE-HEALTHY` 的纳米长尾）一次性验证：纳米随重裂纹模隔离 / 健康纳米满权保留、任意微批切分与重复执行名册指纹一致、临时 SQLite 重启回读逐值一致、换版后旧版结论不进入新对账，以及微批 vs 整批的耗时/峰值内存对比。

启动本地诊断 HTTP 服务（监听 8080 端口，使用临时 SQLite WAL 文件）：

```bash
PYTHONPATH=src python3 -m b4c_pore_align serve --host 127.0.0.1 --port 8080 --db /tmp/b4c_pore_state.sqlite3
```

## 系统模块与数据流

工程采用 `src/b4c_pore_align/` 分层包布局，包含 7 个物理隔离的领域子包，模块间维持严格有向无环依赖，且跨子包仅经 `contracts.py` 与 `service.py` 衔接：

- `billet_batch`：压制坯体记录接入、有效保温窗 `[soak_start_sec, soak_end_sec]` 裁剪、空模腔/填充槽位掩码与规范键微批切分。
- `press_rescale`：版本化特征缩放（压强、感应温场、保压时长、粉体比表面积），隔离缺失哨兵与非有限值，对极端量级（`1e120` / `1e-120`）与零方差通道进行稳健映射。
- `graphite_shield`：石墨模具裂纹与热偶失效分片的物理边界裁决、降权隔离账本记录，并对掺杂纳米烧结助剂的高致密长尾坯体执行分层保留。重裂纹（severe）模具内的纳米助剂随模具损伤整片隔离；仅健康模具的真实纳米长尾保留满权准入。提供与微批切分无关的版本锁定准入名册（`AdmissionRosterReport` + SHA-256 名册指纹），支持微批累积、整批等价、重启回读与换版隔离。
- `die_combiner`：多石墨模具分片确定性归约，基于规范排序与定点有理数锚点平移二阶矩聚合，保障单条、微批、合批、乱序与多模具分片合并五种形态输出严格一致。
- `densify_grad`：版本锁定的残余闭孔孔隙度加权岭回归微批梯度累积、工艺换版清空旧态与梯度范数限幅步进。
- `ceramic_state`：SQLite WAL 持久化检查点，提供工艺规则版本表、批次幂等去重回执、模型检查点乐观锁冲突检测及迟到模次撤回回滚。
- `void_check`：批前/批后有效模腔与孔隙度残差对账、五态等价对拍验证器以及线性吞吐、P95 延迟与 `tracemalloc` 峰值内存基准。

## HTTP 诊断接口

本地服务基于标准库 `http.server.ThreadingHTTPServer` 暴露以下端点：

- `GET /healthz`：健康检查与当前激活烧结规则版本。
- `GET /routes`：已注册 HTTP 路由清单。
- `POST /ceramic/billets/align`：提交一批热压模具坯体微批数据，执行掩码裁剪、缩放、离群隔离、确定性归约、岭回归步进与幂等落库。
- `GET /ceramic/state/checkpoints`：查询当前规则版本下的模型检查点历史与乐观锁修订号。
- `POST /ceramic/shards/retract`：按模具分片编号执行迟到模次撤回并基于剩余有效分片重放检查点。
- `POST /ceramic/rules/activate`：激活新版本热压烧结规则与特征缩放配置，并触发状态隔离。
- `POST /ceramic/admission/reconcile`：提交坯体（或显式 `micro_batches`）执行全局模具健康裁决，返回切分不变的准入名册、名册指纹与守恒对账并按规则版本落库。
- `GET /ceramic/admission/roster?rule_version=...`：回读指定版本（缺省激活版本）的持久化准入名册，换版后默认只读到新版本名册。

详细契约与数据模型请参阅 [docs/SPEC.md](docs/SPEC.md) 与 [docs/DESIGN.md](docs/DESIGN.md)。

## 可选容器部署

如需通过容器方式运行本服务（单容器 `app`，将容器 8080 端口映射至宿主机 `18546` 端口），可执行：

```bash
docker compose up -d --build
curl -s http://127.0.0.1:18546/healthz
docker compose down
```

# 本地运行

当前项目为 Python 3.11 纯标准库工程（零第三方依赖），当前执行环境不提供 Docker，无需创建 `.venv`，也不要运行 `pip` / `uv install` 或 `docker compose`。

直接运行测试（0 秒启动）：

```sh
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
```

若当前环境已预装 `pytest`，也可直接运行：

```sh
PYTHONPATH=src python3 -m pytest -q
```

请优先使用仓库自带的 CLI 子命令（如 `demo`/`run`、`bench`、`fuzz`/`fault-replay`）进行终端探测、压测与对抗验证；启动服务时直接沿用 README 里的本地命令，去掉 `docker compose exec -T app`。

针对“重裂纹模纳米助剂隔离 / 健康模纳米长尾保留 / 微批-整批名册一致 / 重启回读 / 换版隔离”的完整不变量，可直接运行：

```sh
PYTHONPATH=src python3 -m b4c_pore_align roster-check
```

该命令内置确定性叙事夹具，输出 `all_invariants_passed` 与微批/整批耗时、峰值内存对比；新增的 17 项契约测试位于 `tests/test_admission_roster_integrity.py`。

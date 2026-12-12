# Agentic-KVCache

工具调用期间的 KV 缓存恢复调度实验。P1 比较完整策略，P2 在同一 CPU 离散事件模拟器里消融主算法组件，P3 将策略适配到 SGLang 和 HiCache。

[算法索引](../ALGORITHMS.md) · [初筛结果](../experiments/lab/screen/README.md) · [正式结果](../experiments/lab/RESULTS.md) · [实机单波](../experiments/lab/p3b_scale/README.md)

## 复现 CPU 检查

在仓库根目录使用 Python 3.12。以下命令只需 CPU，均不启动推理引擎。首次运行建议先验证索引与校准用例。

```powershell
python -B experiments/check_algorithm_index.py --fresh
python -B -m unittest discover -s experiments/lab
python -B -m unittest discover -s experiments/lab/datasets
python -B -m unittest discover -s experiments -p test_check_algorithm_index.py
python -B -m unittest discover -s experiments/time-domain/read-order
python -B experiments/lab/overview.py
```

查看生成的 `experiments/lab/overview/index.html`。[覆盖表](../experiments/lab/overview/coverage.csv)记录三来源各协议的实际会话数和输入校验值。P1a–P1d 都用 GitHub Copilot、FreeInferenceXL 与 TraceLabXL 的新留出组。P1d 在三个来源各取三包、每包 128 个会话。

## 追加算法

先登记在 [ALGORITHMS.md](../ALGORITHMS.md)，在 [planners](../experiments/lab/planners) 新建带 `decide` 的插件并声明依赖。先用校准包看六轮总等待、静态最优命中和规划时间，保留失败条件。

```powershell
python -B experiments/lab/quick_eval.py
python -B experiments/lab/quick_eval.py Chain-Read --dry-run
python -B experiments/lab/quick_eval.py Chain-Read
```

初筛会核对并复用完成记录，环境或源码不同会生成单独的结果。默认每个新增方法限时 90 秒。正式实验的增量运行和自定义数据集见[实验使用说明](../experiments/lab/README.md)。

## 仓库范围

- 包含策略、模拟器、测试、数据转换、精简的页数与时序输入、选型锁、关键配对结果、绘图脚本、引擎补丁和实验说明。`.gitattributes` 保留原始换行，便于跨机器核对 SHA-256。
- 原始生产轨迹、提示文本、模型、第三方引擎源码、运行缓存、逐事件实机日志及论文工作区保留在仓库之外。部分历史报告的本地附件链接需要原实验归档。新检出后直接查看已有结果，无需跑全部矩阵。若重新执行全量实验，缺少的逐条件缓存会重建。
- [P3 单波](../experiments/lab/p3b_scale/README.md) 包含 64 和 128 会话的汇总与离线对照页。重新采集需要另行准备 Linux、GPU、固定版本的引擎与权重。完整的[六轮服务器评测](../experiments/lab/P3.md)另列计划。

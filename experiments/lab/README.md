# 增量实验入口

[统一 KV 执行层](unified/README.md) 提供五策略共用的调度器、可选 Rust 选序、SGLang 固定版本适配和逐快照复核。新版单波实验与原有 P1、P2、P3b 分开报告。

先读[正式结果](RESULTS.md)、[交互对照表](overview/index.html)、[实验设计](DESIGN.md)、[旧数据核查](AUDIT.md)和[论文修订建议](../../paper/修订建议.md#r07)。本目录与旧实验并存。下列命令从仓库根目录运行，沿用原 Python 环境。本轮验证使用 Python 3.12。只需要查计划时保留 `--dry-run`。

## 当前矩阵与新增算法

新算法先登记到 [ALGORITHMS.md](../../ALGORITHMS.md)，再运行 `python -B experiments/lab/quick_eval.py 注册名`。查看[低成本初筛协议与结果](screen/README.md)，只计算指定方法的缺失版本，复用 Ours 和 MDD-Base 的校准对照。

P1a–P1d 全部使用 [GitHub Copilot、FreeInferenceXL 和 TraceLabXL 的新留出组](datasets/holdout.md)。P1a、P1b 沿用早期资源网格，P1c、P1d 扫描相对容量和高并发。[选型记录](selection/lock.json)固定本轮主方法 Ours。P2 在相同输入上对齐执行规则、逐项移除机制。大规模静态结果和六轮闭环分开。以下示例只检查缺失行，最后一条从已完成的报告生成对照表。

```powershell
python -B experiments/lab/transfer.py --dry-run
python -B experiments/lab/formal.py p1c p1d matched execution same-state ordered --dry-run
python -B experiments/lab/formal.py p1d --add Return-Guide --dry-run
python -B experiments/lab/mechanisms.py --dry-run
python -B experiments/lab/search_probe.py --dry-run
python -B experiments/lab/overview.py
```

在原 128 会话网格追加一个方法，只需补 63 个条件。自定义方法用 `formal.py p1d --plugin example.py --dry-run`。更换数据、筛选单包或先跑几条时用下面的 `bench.py`。正式协议、方法版本与校准锁的校验仍保留。想查看实机实验，可直接核查 [P3a 文件回放](p3a_scale/README.md)与 [P3b 单卡诊断](p3b_scale/README.md)的日志，均无需重启引擎。它们独立于[六轮服务器计划](P3.md)。

## 快速检查

```powershell
python -B experiments/lab/bench.py --list
python -B experiments/lab/bench.py --verify
python -B experiments/lab/bench.py --legacy-grid --methods core MDD-Guard --dry-run
python -B experiments/lab/bench.py --legacy-grid --matched --methods MDD-Exact E Ours --dry-run
python -B experiments/lab/bench.py --data copilot freeinference_xl tracelab_xl --n 128 --capacity .5 1 --methods MDD-Base Ours MDD-Guard --dry-run
```

`core` 表示原修订版 13 种方法。`--legacy-grid` 将 N、容量和读速设为修订版的候选网格，旧三来源有 122 个可行条件。首条网格预览应命中 1,586 行，新增 MDD-Guard 需算 122 行。第二条网格应命中 366 行，含 122 行原生 Ours 和另外 244 行执行控制一致的 E 与 MDD-Exact。统一执行的历史对照没有规划耗时，字段留空。报告内的计时不用于跨机器或跨进程数排名。

移除 `--dry-run` 才会计算缺失项，可附加 `--jobs 4 --tag my_trial`。`--pack test1` 限定测试包。`--turn 1 6` 计算独立预热的第 1、6 轮快照，按顺序重新精确求解驻留，输出 `ordered_J_us`。默认完整闭环输出 `J_us`。`--matched` 仅接受有序规划器，统一启用缺页返回重排与前序保护。外部方法使用原生执行。单轮即时恢复、共同前缀、完整干预组合、早期 27/108 条件的原始执行器不由本命令替代，见设计中的迁移清单。

## 更换方法和数据

[方法目录](methods.py)保留已有 34 个方法的决策方式，另加 MDD-Guard。扩展时建议在单独的 Python 文件里写一个纯决策函数。例如在 `example.py` 中委托给已有的按返回序求解方法。

```python
from policies import decide as builtin

def decide(jobs, capacity, delta):
    return builtin("D", jobs, capacity, delta)
```

```powershell
python -B experiments/lab/bench.py --data copilot --pack test1 --n 8 --methods Ours MDD-Exact --matched --plugin example.py --tag plugin_test --dry-run
```

文件名去掉后缀即方法名。只加载可信代码。每个 job 为 `(总页, 热页, 剩余返回时间, 预估持有时间)`。插件返回 `policies.Decision(order, keep, delay)`，顺序为零基全排列，保留页数和非负延迟按输入编号给出，时间单位为微秒。模拟器采用 Ours 的执行规则。插件依赖其他文件时在模块顶层声明 `DEPENDENCIES = ("helper.py",)`，路径相对插件文件。使用固定种子并将参数写进插件或声明的依赖。运行器不会自动发现环境变量、联网查询和未声明依赖。

`--data` 接受压缩或普通 JSON 路径，也能直接用 `lmcache freeinference tracelab copilot freeinference_xl tracelab_xl`。新文件遵循[原加载器](../redesign/cpu/run.py)约定。顶层提供 `dataset`、`baseline_page_us` 和 `sets`，后者含 `cal` 与至少一个测试包。每个会话含全局唯一的 `session_id` 和非空 `records`，每轮的 `n_pages` 为正整数，`gap_us`、`u_hat_us`、`use_us` 为非负整数。只有执行器可见 `use_us`。数据清洗和校准另存来源、授权、单位、筛选和拆分说明。参考 [Copilot](datasets/copilot.md) 和 [XL](datasets/expanded.md)。

## 稳定复用与审计

- [frozen.json](frozen.json)固定 25 个关键文件的 SHA-256。早期归档和首版只作参考，修订版按输入内容、源文件、实际执行开关、容量、页时间、会话包与批长匹配。不同名字的旧方法不自动映射。
- [matrix.py](matrix.py)逐项检查，缺失的结果由 [engine.py](engine.py) 在独立进程计算。每个完成项原子写入 `cache/<SHA-256>.json`。中断后原命令能继续。新插件或新数据不会让其他行失效。公共执行器和共享方法文件变动可能使涉及它们的行全部失效。绘图、报告、论文和标签不参与决策缓存键。
- 报告按 `results/<标签>/<摘要>/` 分开。`runs.csv` 含逐项结果与来源，`summary.csv` 按来源和全部条件给配对统计，`skipped.csv` 记录各方法共同不可行的条件，`manifest.json` 保留输入和方法散列。相同报告重复读取时校验文件，发现改动会报错。请将缓存和报告一起保存。缓存命中不等于重新测量时间。
- 已生成的报告包括[旧网格](results/reproduce/8aa1d5ac3747/summary.csv)、[预实验完整策略](results/pilot-native/c9393783dec2/summary.csv)、[统一控制](results/pilot-matched/15e6ea976a01/summary.csv)、[独立快照](results/pilot-ordered/8b25a7847a47/summary.csv)、[实际缺页竞争](contention/summary.csv)和[独立最优核验](validation/summary.csv)。预实验均属已见数据。

以下前三条只核对既有存档并写入本目录的审计文件。第四条会在内存中复算旧协议下的版本差异与 1,000 例独立最优值，保留历史输入不变。

```powershell
python -B experiments/lab/audit_archive.py
python -B experiments/lab/audit_theory.py
python -B experiments/lab/audit_paired.py
python -B experiments/lab/audit_versions.py
python -B -m unittest discover -s experiments/lab
python -B -m unittest discover -s experiments/lab/datasets
```

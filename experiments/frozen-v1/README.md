# 第一轮使用的求解器与执行器

这里保留了正式 P1/P2、P3a 和单卡 P3b 启动时的代码版本。P3b 用自己的引擎驱动，只复用这里的前缀求解器。两个源文件的 SHA-256 取自[首轮清单](../redesign/resource/results/run_manifest.json)。

| 文件 | SHA-256 |
|---|---|
| [prefix_solver.py](prefix_solver.py) | `d3a78dffd770765f7b1b8a6c8947b5dfc944ba5eaa951eae22b857e774da7bbd` |
| [simulator.py](simulator.py) | `4865d8e1d5927a5d60357527fcdbb1cae0a2f6fb9ce67bf007d2dc2741ca5357` |

## 复核旧实验

[导出工具](export.py) 在新的目录内按实验原有的相对路径放置源码、冻结输入、首轮 CPU 单元记录和 P3a 日志，校验两份清单中的源文件。它不会替换当前工作区中的实现。用下面的命令核对旧执行器、重做 CPU 小样本和复算文件交付时钟。

```powershell
$copy = Join-Path $env:TEMP ("kv-v1-" + [guid]::NewGuid().ToString("N"))
python -B experiments/frozen-v1/export.py $copy
python -B "$copy/redesign/cpu/test_replay.py"
python -B "$copy/redesign/cpu/run.py" --smoke --data "$copy/redesign/data/lmcache.json.gz" --out "$copy/redesign/cpu/results/smoke"
python -B "$copy/redesign/resource/diagnose.py"
```

去掉 `--smoke` 并指定新输出目录可重跑完整 CPU 网格。旧的 `diagnostic_trace.py`、`release_metrics.py` 和 `paired_probe.py` 也在这个副本里运行。物理复测仍需本机 WSL、校准挂载点与上游 SGLang Python 路径。导出内容不含模型、引擎安装和 GPU 运行目录。

当前工作区的 [CPU 复核](../redesign/cpu/refresh_eval.py) 读取这里的旧求解器，显式关闭两项新执行规则。逐条件对照首轮 11 个确定性指标，耗时统计单独记录。[GPU 启动器](../redesign/gpu/run.py)和[原始文件交叉回放](../redesign/resource/diagnose.py)直接校验本目录的相应文件。

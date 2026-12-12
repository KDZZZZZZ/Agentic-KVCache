# Ours 与 MDD 的对照

[两页图册](mdd_results.pdf) · [LaTeX 插图和图注](latex_includes.tex)

| 问题 | 图 | 图表数据 | 原始依据 |
|---|---|---|---|
| CPU 主表哪个对照累计等待最少？ | [图 1](01_cpu_ranking.pdf) | [各来源累计微秒](01_cpu_ranking.csv) | [修订版逐条件记录](../../cpu/results/refresh/)与[主表方法](../../cpu/run.py) |
| 给 MDD 加入相同机制后差距多大？ | [图 2](02_mdd_controls.pdf) | [分来源胜负和降幅](02_mdd_controls.csv) | [同规则配对](../../cpu/results/refresh/matched.csv)和[实验说明](../../cpu/refresh_results.md) |
| 为什么逐条件胜少负多，累计等待仍略低？ | [图 2b](02b_matched_balance.pdf) | [正负差和净差](02b_matched_balance.csv) | [返回序保底与执行规则](../../cpu/refresh_controls.py) |
| 真实文件和单卡实测中，哪个策略最快？ | [图 3](03_physical.pdf) | [两个后端各四个条件](03_physical.csv) | [文件回放](../../resource/results/summary.csv)与[单卡正式记录](../../gpu/results/runs.csv) |

## 如何解释结果

CPU 主表比较 Ours 与九个对照，包括 MDD-Base、按需 LRU 和七个[论文策略适配](../../../kv-replay/kv_experiments/PAPER_BASELINES.md)。按累计额外等待 $J$，MDD-Base 在三个来源上均排对照第一。七个论文适配中 CacheWise 最低。这些排名限于图示方法和指标。

首轮 Ours 相对 MDD-Base 少等 7.65%。看到首轮结果后修订，在原有条件上少等 15.84%。降幅按双方累计等待之差除以对照累计等待计算。三个来源各复用两个会话包，合计 122 个可执行条件。LMCache 会话数不足以运行 64 并发，[10 个缺失条件](../../cpu/results/refresh/lmcache/skipped.csv)未计入。所有方法共同零等待的 92 个条件计入平局。其余 30 个条件中，MDD-Base 有 21 次是最佳外部基线，修订版有 26 次严格胜过全部九个基线，1 次与当次最优基线相等，3 次落后。

图 2 依次给 MDD 加入精确驻留、缺页返回时重排和前序读页保护、返回序保底。最后一行的两种方法都把自己生成的计划与按工具返回时间排序的计划比较，保留代价较低的完整计划。7 个胜出条件省下 127.396 秒，13 个落后条件多等 126.208 秒，102 个条件持平，合计净省 1.188 秒。累计差距很小，现有数据无法支持排序规则稳定领先。

[另一次 128 会话预实验](../../../lab/results/pilot-native/c9393783dec2/summary.csv)在 Copilot、FreeInferenceXL 和 TraceLabXL 共 8 个条件上进行。修订版对 MDD-Base 为 3 胜 2 平 3 负，累计少等 0.082%。这些场景单独报告。

图 3 的 Ours 使用首轮算法，MDD 使用精确驻留。每个后端为两个 LMCache 会话包、两档容量、六种策略，每格运行一次。文件回放累计 48 次恢复的额外等待。单卡采用 4070 Ti SUPER 上的 SGLang，每种策略平均 288 次从工具应返回到用户端收到首个词元的时长，包含排队、缓存处理和推理。两个指标分别排名。

文件读取时间有波动。在两个紧容量快照上共用 28 条实测交付序列、每批最多 16 页时，首轮 Ours 与 MDD-Exact 的[逐事件记录](../../resource/results/diagnostic/mechanism.csv)全部相同。[修订版文件复测](../../resource/results/refresh/pairs.csv)只测了修订版、首轮与 CacheWise。[单卡实验](../../gpu/README.md)也没有对应的修订版实测。

## 复现

从仓库根目录依次执行。单图使用 Matplotlib 与中文字体，输出矢量 PDF、300 dpi PNG 和 CSV。合并图册另用现有的 [Panel 排版工具](../../../../figures/comparison/style.py)、ReportLab、PyMuPDF 和 Windows 微软雅黑、Segoe UI。脚本仅读取记录和生成图表，不启动回放。更换输出目录时给所有命令指定相同的 `--output`。

```powershell
python -B experiments/redesign/figures/mdd/plot_rank.py
python -B experiments/redesign/figures/mdd/plot_gaps.py
python -B experiments/redesign/figures/mdd/plot_balance.py
python -B experiments/redesign/figures/mdd/plot_physical.py
python -B experiments/redesign/figures/mdd/report.py
```

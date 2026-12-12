# 用一次完整试算改进自由选序，或继续搜索到全局最优

[推导与证明](../../../DERIVATION_PACKAGE.md) · [按原序筛查移位](relocate.py) · [自由序求解器](certified_solver.py) · [实验插件](Relocate-1.py)

**若用于频繁重规划，先看 `Relocate-1`。** 它沿用当前 `Ours` 的完整计划。每次抽走一个请求，保留余序，利用两条乐观时间线同时评价所有插入位置。只对可能节省最多等待的一个候选重新精确求驻留，严格改善才接受。可以跳过任意多项，包含原三请求窗口够不到的移动。单次规划 $O(N^2\log N)$ 时间、$O(N)$ 工作空间。

**若要知道还能省多少，使用 `optimize`。** 它默认从 `Ours` 开始，先反复求最佳移位，再跨越局部最优搜索。启用原计划时间条件时，假设某一项最先获得提前收益，由此得到每个可能首项的下界。不同假设投影到一棵树。还可以随时按展开次数停下，读取 `lower` 与 `plan.cost`。全局搜索最坏仍需阶乘数量级的前缀，不能用在线版本的复杂度描述它。

## 1. 修订版 122 个条件的六轮闭环

使用[修订版调度与执行](../../redesign/cpu/refresh_results.md)的三套已见输入。全部方法在同一 `Ours` 执行器上运行，`paired`、软保留、批长 16、缺页返回重排、读序保护、无额外读门控。所有方法只看当前快照。基线的全部非计时字段与修订版 122 个条件逐项一致。早期时间域实验的执行器设定有所不同，因此重新跑了两种 W3 方法。

| 选序方法 | LMCache 34 | FreeInference 44 | TraceLab 44 | 总等待合计（秒） | 对 Ours 胜 / 平 / 负 |
|---|---:|---:|---:|---:|---:|
| Ours | 180.028 | 2,689.383 | 3,219.333 | 6,088.745 | 0 / 122 / 0 |
| Return-W3 | 179.992 | 2,630.103 | 3,218.457 | 6,028.551 | 6 / 108 / 8 |
| HotBeam-W3 | 180.080 | 2,609.909 | 3,218.457 | 6,008.445 | 8 / 107 / 7 |
| **Relocate-1** | **179.992** | 2,465.243 | **3,218.457** | **5,863.691** | **8 / 109 / 5** |
| Relocate（移位至局部最优） | **179.992** | **2,463.548** | **3,218.457** | **5,861.996** | 7 / 108 / 7 |

[逐条件对照](results/controls_cells.csv) · [对照汇总](results/controls_summary.csv) · [完整移位的规划记录](results/replay_cells.csv) · [规划汇总](results/replay_summary.csv)

- `Relocate-1` 相对 `Ours` 少等 225.054 秒，降幅 3.70%，相对 `HotBeam-W3` 少等 144.754 秒，降幅 2.41%（6 胜、112 平、4 负）。18,623 次规划中实际额外精算 1,552 次，接受 391 次。`Relocate` 额外精算 196,182 次，合计仅比单次版再少等 1.695 秒。单次版保留了完整移位相对 `Ours` 净节省的 99.25%。
- 收益主要来自 FreeInference，`Relocate-1` 累计降低 8.33%，5 胜、34 平、5 负。`test2` 半容量的 16、64 请求条件分别节省 101.830 和 95.265 秒，合计占该来源净收益约 88%。LMCache、TraceLab 的降幅分别仅 0.020% 和 0.027%。各条件复用会话，合计按绝对等待加权，不能当成独立重复或普遍改善。
- 单次版在 122 个条件中 P99 有 5 降、113 平、4 升。上面两个大幅改善条件的 P99 各上升 12.4085、4.491 秒。`test1__n32__c0.5__b1` 的总等待反而多了 11.984 秒。每次决策重新生成输入，局部改进不保证闭环单调。
- 以上都是 CPU 模拟等待，不含规划器的运行时间。没有声称 GPU 端到端收益。两组并行回放的调度负载不同，计时只作为诊断。[单进程复测](results/timing.csv)按条件轮换三种方法各三次，核对总等待、P99、读页和重规划次数，先取每个条件的规划墙钟中位数再求和。`Ours` 用 3.928 秒，`Relocate-1` 用 8.641 秒，`Relocate` 用 31.230 秒。单次版约为原版的 2.20 倍、多轮版的 27.7%。

## 2. 先检验能否找到已知的全局最优解

四个既有数据集各自使用原始刻度。输入覆盖 2 至 6 个请求。读取同一份[旧顺序档案](../refinement/results/plans.csv)，重算每个原序的保留向量和等待。下表为命中已知 OPT 的实例数。`Ours` 是该档案的版本。移位列均从对应基线反复求最佳单请求移位。完整求解从 `Ours` 开始，开启动作投影并求到证书闭合。

| 快照 | Ours | Ours + 移位 | HotBeam-W3 | HotBeam-W3 + 移位 | 全局求解 | OPT 总和 |
|---|---:|---:|---:|---:|---:|---:|
| random180 | 134 | 172 | 176 | 177 | 180 | 30,774 |
| stress288 | 261 | 288 | 288 | 288 | 288 | 32,615 |
| archive1000 | 929 | 989 | 990 | 996 | 1,000 | 9,213 |
| fresh900 | 664 | 850 | 882 | 888 | 900 | 147,552 |

[逐例顺序和证书](results/comparison.csv) · [分组汇总](results/summary.csv) · [已有 OPT 来源及逐页核对](../refinement/README.md)。每次全局求解都核对 `lower = plan.cost = OPT`、固定序复算、指定时刻可行的 $K$ 区间以及等待面积。四种精确配置共 9,472 次。用 `Ours` 开始的移位在 fresh900 仍有 50 例未达最优，不能把移位当成精确算法。

**时间条件本身的贡献。** 三种对照均以相同 `HotBeam-W3` 原序热启动，关闭移位，仅改变对逐请求时刻的处理。fresh900 不加时间条件展开 3,663 个前缀，按首个提前者分树展开 5,645 个，先投影再搜索展开 3,554 个。四组总计分别为 5,703、8,550、5,523。投影减少了约 3.2% 的展开，仍增加了预处理耗时。这里的展开数不含根界构造与移位精算。原序带来的在线收益主要来自第一节的快速移位。

## 3. 更大快照的最优性和预算

在 122 个旧资源条件各取第 1、6 轮，按 [lab 的独立预热口径](../../lab/engine.py) 构造 244 个快照。每轮用该轮页数预热，使用估计持有时长。它们与闭环重规划时的中间状态不同。

- [32 次展开](results/trace_summary.csv) 下，244 个快照中 188 个初始代价为零。整合版证明 201 个最优，其中 13 个为正代价。与普通搜索相比，在相同上界下仅增加首项时间投影未改变这些组的最优命中和累计等待。开启移位后有 12 个快照优于 `Ours`。所有移位轮次合计 181,283 个替代顺序，只需精算 364 个，跳过 99.80%。[逐例结果](results/trace_snapshots.csv)
- 独立快照上，FreeInference 的 `Ours`、`HotBeam-W3`、`Ours` 加移位的累计有序等待分别为 1,274.279、1,236.959、1,202.684 秒。移位比 `Ours` 降低 5.62%。在这组预算内，后续精确搜索没有进一步改善这批移位方案的总等待。
- [加深求解](results/deeper.csv) 只对全部 8 和 16 请求快照施加 65,536 次展开上限。60 个 8 请求和 84 个 16 请求快照均证明全局最优，分别有 13 和 20 个正等待。最大的实际展开数为 12,309。对应 FreeInference `test2__n16__c0.5__b1` 第 6 轮，等待从 63.7145 秒降到 53.4675 秒，单次求证约需 12.5 秒。32、64 请求的正等待快照仅给出有界解，未宣称均达到最优。
- 这里的轨迹最优性来自上下界闭合。逐页独立搜索只用于小实例。所有数据都是方法开发或已见回放，未更改正式选型和新留出。

## 4. 调用与复现

在本目录下使用 Python 3.12，沿用项目环境，无新增依赖。`order` 可换成任意已有排列。`max_expansions` 只限制展开次数，不是墙钟限制。未设置上限会一直求到全局证明，困难实例的内存和时间开销可能很大。

```python
from certified_solver import optimize, page
from relocate import improve

jobs = [(1, 0, w, u) for w, u in ((1, 8), (9, 1), (3, 2), (7, 4))]
seed = page.fixed(jobs, 1, (0, 1, 2, 3))
online, trials = improve(jobs, 1, 1, seed, limit=1)
result = optimize(jobs, 1, order=seed.order)
assert (seed.cost, online.cost) == (18, 18)
assert result.optimal and result.lower == result.plan.cost == 16
assert result.plan.order == (2, 3, 1, 0)
```

从仓库根目录运行以下命令。先生成两组闭环对照，再做单进程计时。结果只写本目录的 `results`。不改论文、冻结实验或正式算法。最后一条为现有实验平台的插件预览。

```powershell
python -B -m unittest discover -s experiments/time-domain/certified -v
python -B experiments/time-domain/certified/compare.py
python -B experiments/time-domain/certified/trace_check.py
python -B experiments/time-domain/certified/deeper.py
python -B experiments/time-domain/certified/replay_check.py --workers 3
python -B experiments/time-domain/certified/replay_controls.py --workers 3
python -B experiments/time-domain/certified/timing.py
python -B experiments/lab/bench.py --data freeinference --pack test2 --n 16 --methods Ours --plugin experiments/time-domain/certified/Relocate-1.py --dry-run
```

[搜索测试](test_certified.py)含独立逐页 oracle、整数保留总量与排列穷举、前缀下界、首项投影、支配、分数时间、超出浮点精度的差值和单项移位的严格局部最优反例。[移位测试](test_relocate.py)还覆盖 9、12、16、24、32 请求的 6,243 个插入位置，按页枚举所有保留总量逐个查验下界。

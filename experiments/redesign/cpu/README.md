# CPU 配对回放

**版本说明**　下文的 P1/P2 主表、零等待回归和合成对照来自[首轮冻结版本](../../frozen-v1/README.md)。单卡 24 组完成后，正式入口为 Ours 增加了返回序保底、缺页返回时重排和前序页保护。修订版的 122 个条件、统一执行规则的消融、反例和复现命令见[修订实验报告](refresh_results.md)。在当前工作区重跑请使用该报告的独立输出路径。复现以下首轮记录请在冻结副本运行。

同一份会话、页池、读速和初始驻留分别交给各策略。主比较的结果单位是一个会话包在一个资源条件下的多轮总额外等待 $J$，单位为微秒。客户端接到恢复的时刻由事件钟生成。规划函数和整个回放的计算开销另外用本机墙钟记录。

## P1 与 P2 的策略

| 输出 ID | 决策与归属 |
|---|---|
| A | 主表 LRU。工具返回后按需读取，按 LRU 释放尾页。 |
| MDD-Base | 主表 MDD，也是 P2 的 Base。按修正交期规则选择读序，允许立即预读，保留热页至遇到压力，再用公共 LRU 驱逐。 |
| TripleKV-Oracle、Nalar、CacheWise、RR-Evict、TokenCake、Continuum、MIA-style | 主表的论文策略适配。统一向各策略提供当前已知前缀、相同的返回时刻和同一份持页时长估计。每种机制的简化范围见[适配说明](../../kv-replay/kv_experiments/PAPER_BASELINES.md)。 |
| Ours | 主表的本文算法；零等待早退、完整两候选、精确边际等待以及后缀下界。正式入口为 [solve_with_prefixes](../../prefix-study/prefix_solver.py)。 |
| MDD-Exact | P2 的 Retention。与 MDD-Base 共用同一个 MDD 顺序，改用给定顺序的精确驻留计划。 |
| Marginal | P2 的 Greedy。与 Ours 共用零等待早退、同一候选集、相同的平局规则和最终驻留求解，只以精确边际等待排序入围请求。 |
| E | 归档乐观评分版，用于新旧同条件对照。历史表中的 MDD 使用精确驻留，对应这里的 MDD-Exact。 |

在多轮运行中，MDD-Base 与 MDD-Exact 使用相同的选序函数。策略改变驻留后，后续快照可以分化。为单独测量驻留，另取每个会话包对应轮次的独立挂起快照，在同一输入上一次确定 MDD 恢复和读页顺序。参考分配采用尽早读取、需要槽位时按共同 LRU 裁去尚未开始的热请求尾页，再将这些裁剪移到时刻零。按该向量与精确向量分别求最早的**有序**恢复代价。两组使用相同的读与释放约束，区别只在初始驻留。这个静态控制的等待与闭环即时恢复口径分别存放。[同序配对代码](fixed_order.py)

## 资源和执行条件

- 并发 $N$ 取 8、16、32、64。每个 $N$ 取留出包前 $N$ 个不同会话，关联系列保留原顺序。同一资源扫描重用会话。
- 默认中心读速下，每个 $N$ 运行 0.5、1、1.5、2、3 倍容量。其中 1 倍是校准包里每轮同时挂起的 $N$ 个会话所需总页数的中位数，使用完整的不重叠校准组。倍数越大，内存越宽松。另在 $N=16$、1 倍容量处取 0.5、1、2 倍读速。无法容纳单个请求的条件与缺少真实会话的条件均进 `skipped.csv`。
- 逐页理想模式在起点一次裁尾并保护计划内页。引擎模式的一条通道每次最多读取 16 页，允许按需裁尾、恢复后释放。MDD-Base、MDD-Exact、Marginal、Ours、E 的未保护页均用公共 LRU，紧急需求可以按需解除最少数量的软保护。外部策略沿用各自的驱逐机制。
- LMCache 与 TraceLab 的 64-token 等价页以实际 16 页批次从提交至可用的中位成本折算为每页 8,796 µs，CPU 以页数线性缩放其它批长。FreeInference 的原生 16-token 块采用预设的 500 µs 情景。不同批长的真实服务曲线另在物理回放中测量。
- 所有策略在槽位释放时重新考虑受阻预读，可以在同一时刻尝试其它可派发请求。TripleKV 还会在保护到期时被唤醒。120 秒保护期限从预取请求发出时起计，已成功读入的组在读完时进入相应队列。CPU 实现以私有请求前缀为组，同一个组可分批读入。各策略共享读带宽、虚拟时钟以及普通需求优先权。[执行器](../../kv-replay/kv_experiments/simulator.py) · [TripleKV 的保护与超时](https://arxiv.org/html/2611.25112v2#S5.SS3)
- 每个非空挂起组都经过同一个 [decide](../../kv-replay/kv_experiments/policies.py)。`plan_cpu_ms` 与 `plan_p95_us` 计该入口；`replay_wall_ms` 还含适配策略逐事件选择、驱逐和整个事件循环。运行先预热各策略的导入。规划 CPU 耗时单独报告，多线程或多进程争用可能改变墙钟读数。

## 输入与输出

输入是 JSON 或压缩 JSON，顶层含 `dataset`、`basis`、`unit`、`page_tokens`、`baseline_page_us` 和 `sets`（也接受 `packs`）。`cal` 提供校准，其他键为留出包。每包由独立 `session_id` 和有序 `records` 构成；各轮提供 `n_pages`、`gap_us`、`u_hat_us`、`use_us`。调度器读取前三项，执行器使用末项生成释放时间。所有时间为非负整数微秒，页数为正整数。驱动核验会话跨包互斥，并记录实际数据和执行源码的 SHA-256。

在项目根目录执行，给每套独立数据指定独立输出目录。可用 `--workers 1` 单独测 CPU 开销，`--smoke` 仅运行中心条件下的八会话回放。

```powershell
python -B experiments/redesign/cpu/run.py --data experiments/redesign/data/lmcache.json.gz --out experiments/redesign/cpu/results/lmcache --workers 3
python -B experiments/redesign/cpu/run.py --data experiments/redesign/data/freeinference.json.gz --out experiments/redesign/cpu/results/freeinference --workers 3
python -B experiments/redesign/cpu/run.py --data experiments/redesign/data/tracelab.json.gz --out experiments/redesign/cpu/results/tracelab --workers 3
python -B experiments/redesign/cpu/test_replay.py
python -B experiments/redesign/cpu/regression.py --out experiments/redesign/cpu/results/regression
python -B experiments/redesign/cpu/stress.py --out experiments/redesign/cpu/results/synthetic
python -B experiments/redesign/cpu/release_metrics.py lmcache freeinference tracelab --workers 3
```

`cells/` 保存逐条件原始结果，可中断续跑。`runs.csv` 包含 $J$、均值、P50/P95/P99、物理读页、驱逐页、CPU 开销和完工时间。`paired.csv` 给出同一输入下逐对差值，`summary.csv` 按数据集内的会话包、并发、容量和读速分别计胜/平/负，并记录累计相对降幅。后者按 $1-\sum J_\mathrm{subject}/\sum J_\mathrm{control}$ 计算。分母为零时留空。`fixed_order.csv` 单独保存有序快照的驻留对比。资源条件与同一包中的会话相互关联，重复条件没有生成额外的独立会话包。

对原论文 648 个快照条件的回归找回了全部 136 个有缺页且精确可行的条件。逐页模式在 136 个条件中实现零等待，统一引擎模式实现 64 个，归档引擎规则复现 58 个。这一对照复用原论文样本，计入执行规则验证。[逐条件数据](results/regression/zero_snapshots.csv) · [计数](results/regression/zero_summary.json)

在同样的冻结输入和参数下，事件复核另存 `release_turns.csv.gz` 和 `release_summary.csv`。前者按会话、轮次、策略记录工具返回、恢复、使用结束和解锁页数，后者汇总每个条件的首次和末次使用结束、工具返回至解锁的 P95 与逐轮相对 Ours 的解锁先后。每次复核都要求从事件重建的 $J$ 与原始运行逐条件精确相同。使用结束表示整组页可以回收；闭环中下一请求可以继续复用这些页。

## 新留出数据的结果

| 来源 | 实际资源条件 | Ours 相对 MDD 胜 / 平 / 负 | 累计总等待降幅 | Ours 相对 Marginal 胜 / 平 / 负 |
|---|---:|---:|---:|---:|
| [LMCache](results/lmcache/summary.csv) | 34 | 5 / 27 / 2 | 11.02% | 0 / 33 / 1 |
| [FreeInference](results/freeinference/summary.csv) | 44 | 13 / 29 / 2 | 10.78% | 6 / 33 / 5 |
| [TraceLab](results/tracelab/summary.csv) | 44 | 7 / 36 / 1 | 4.27% | 0 / 44 / 0 |

三个来源在主表 MDD 对照中的平局均为双方零等待。LMCache 的校准、两个正式包分别有 37、36、36 个不同会话，64 并发的十个条件单列缺口。在 732 个固定 MDD 恢复顺序的快照中，精确驻留令总等待更低的有 102 个，其余 630 个持平。Ours 与乐观前缀评分版本 E 在全部闭环条件中总等待相同。单独切换后缀下界，FreeInference 和 LMCache 的累计等待分别升高 2.53% 和 0.52%，TraceLab 持平。

## 合成压力诊断

三个固定种子各生成八个四请求模板。每个模板同时跑严格错开的返回时刻与共同短截止期、常规资源与持页时长乘八及单页读取时间乘八，以及紧容量与可容纳全体页的宽容量。初始热状态保持一致。每个实例共需至多七页，以便让独立搜索枚举起点裁剪、逐页交错读取与自由恢复，得到真实最优总等待。MDD 取同序 LRU 的静态保留向量，四个方法随后都按相同的逐页即时恢复规则执行。

288 个合成条件中，Ours 有 263 个达到全局最优，Marginal 为 251 个，MDD-Base 为 211 个，归档 E 为 263 个。Ours 与 Marginal 的等待对照为 14 胜、272 平、2 负，与归档 E 在全部条件中相同。合成时钟用刻度计等待，CPU 规划开销用微秒计，原始文件分别保留。这些条件描述参数扰动的影响；真实负载中的发生频率由独立轨迹测量。[生成器与计时](stress.py) · [逐实例最优值、等待与规划耗时](results/synthetic/runs.csv) · [分情形比较](results/synthetic/summary.csv)

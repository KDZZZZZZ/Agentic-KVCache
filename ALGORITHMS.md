# KV 恢复调度算法总览与取用指南

这里集中维护可取用的算法、推导、实验和已知局限。按**方法名**搜索可定位实现，按**目标**选入口。统计版本为 2026-12-12。覆盖 [lab 的 35 个内置方法](experiments/lab/methods.py)、[选序与消融插件](experiments/lab/planners)、[移位插件](experiments/time-domain/certified/Relocate-1.py)、离线求解器、理论子程序与历史对照。

| 目标 | 取用入口 | 能得到什么 |
|---|---|---|
| 核查统一执行与实机差距 | [统一执行层 v1](experiments/lab/unified/README.md) · [逐组数据](experiments/lab/unified/results/summary.csv) | 复用 Native/A、TripleKV-Oracle、CacheWise、MDD-Base 与 Ours。Copilot 三包三规模单波，Ours 对 MDD 的 P1 累计等待少 9.50%，约束 CPU 就绪少 0.48%，准入多 0.21%。15 组真实主存与文件测试仅验证正确性，GPU 待测。 |
| 初筛新增算法 | [低成本测评](experiments/lab/screen/README.md) · `python -B experiments/lab/quick_eval.py 注册名` | 仅用 CPU 跑 fresh900、三来源 18 个校准闭环和 128 请求计时。已有版本复用缓存。 |
| 复现正式主结果 | [`Ours` 与正式协议](experiments/lab/RESULTS.md) | 正等待时与返回序择优。正式选型已锁定，线上执行还要对齐重规划和读序保护。 |
| 只给定一个顺序，或判断零等待 | [`page.fixed`](experiments/kv-replay/kv_experiments/page.py) | 任意给定序的最优裁尾、恢复时刻和等待。传返回序可精确判定自由序零等待。 |
| 频繁重排，允许最多一次额外精算 | [`Relocate-1`](experiments/time-domain/certified/Relocate-1.py) | 利用原序的时间条件，静态代价不升。旧三来源闭环有净收益和局部退化，仍是探索候选。 |
| 追求小快照上更好的可行解 | [`HotBeam-W3`](experiments/time-domain/refinement/search.py) 接 [`descend`](experiments/time-domain/certified/relocate.py) | fresh900 命中 888 例，保证单请求移位局部最优。需单独评估耗时。 |
| 回答「还可能省多少」 | [`optimize`](experiments/time-domain/certified/certified_solver.py) | 返回可行计划和全局下界。二者相等时该快照已达全局最优，未闭合时报告差额。 |

[直接调用](#use) · [理论基础](#theory) · [选序算法与复算](#orders) · [原序时间条件与极限](#limits) · [闭环和实机](#replay) · [基线与旧版](#history) · [新增算法模板](#maintain)

<a id="use"></a>
## 1　直接调用

从仓库根目录使用既有 Python 环境。每个请求为 `(n, r, w, u)`，分别是总页数、起始热前缀页数、距工具返回时间、恢复后的占用时长。容量 `M` 为正整数，$0\le r_i\le n_i\le M$，$n_i>0$，$\sum_i r_i\le M$。时间非负，每页读时 $\delta>0$。精确求解用同一单位的整数或 `Fraction`，lab 回放采用整数微秒。请求编号从 0 开始。

```python
import sys
sys.path[:0] = ["experiments/lab", "experiments/time-domain/certified"]
import methods
from certified_solver import optimize, page
from relocate import improve, descend

jobs = [(1, 0, w, u) for w, u in ((1, 8), (9, 1), (3, 2), (7, 4))]
M, delta = 1, 1
decision = methods.decide("Ours", jobs, M, delta)
seed = page.fixed(jobs, M, decision.order, delta)
one, trials = improve(jobs, M, delta, seed, limit=1)
local, passes, calls = descend(jobs, M, delta, seed)
result = optimize(jobs, M, delta, order=seed.order, max_expansions=32)
print(result.lower, result.plan.cost, result.optimal, result.plan.order)
assert result.lower <= result.plan.cost <= local.cost <= seed.cost

# 复核严格局部最优的例子。这里特意改用原序 ABCD。
abcd = page.fixed(jobs, M, (0, 1, 2, 3), delta)
assert descend(jobs, M, delta, abcd)[0].cost == abcd.cost == 18
exact = optimize(jobs, M, delta, order=abcd.order)
assert exact.optimal and exact.lower == exact.plan.cost == 16
```

- `methods.decide` 接收内置名称。历史对照 `SPT`、`Greedy-SRPT`、`six-rule-adaptation`、`B`、`C`、`D` 等用 `methods.policies.decide(name, jobs, M, delta)`。`Decision.order` 是排列，`keep`、`delay` 按**输入编号**索引，分别为建议保留页数和最早读门限。`page.fixed(jobs, M, order, delta)` 会重算驻留，返回 `Plan`，其 `starts`、`keep` 也按输入编号索引。对纯驱逐策略、JIT 门控或允许提前恢复的执行器，这样重算只能评价顺序本身。
- `improve`、`descend` 的种子要用同一快照、同一页时间的完整精确计划。`optimize` 可省略 `order` 使用当前 `Ours`。`max_expansions` 只限前缀展开次数，根界与默认的移位预处理另计。若只想测搜索可传 `refine=False`。
- [插件和回放说明](experiments/lab/README.md)提供数据选择、缓存和输出字段。下面两条只预览。实际跑之前核对输入来源和预计缺失行，移除 `--dry-run` 后才计算。插件通过路径加载。

```powershell
python -B experiments/lab/bench.py --data freeinference --pack test2 --n 16 --methods Ours --plugin experiments/time-domain/certified/Relocate-1.py --dry-run
python -B experiments/lab/formal.py p1d --plugin experiments/time-domain/certified/Relocate-1.py --dry-run
```

<a id="theory"></a>
## 2　理论基础与证据强度

**目标和边界。** 一个确定性快照，私有前缀页，初始可免费裁尾，后备副本有效，单条恒速读通道，发起读时占槽。恢复时刻 $a_i\ge w_i$，全部 $n_i$ 页持有到 $a_i+u_i$。总额外等待 $J=\sum_i(a_i-w_i)$，越小越好。给定排列 $\pi$，约束恢复时刻按序非降，允许同刻，最小值记为 $F(\pi)$。自由序最优 $J^\star=\min_\pi F(\pi)$。闭环会在新状态上重算，持有时间可能只是估计，在线实际等待另记。

**如何读保证。** 「全局精确」覆盖全部合法顺序或明确指定的判定问题。「给定序精确」只优化该序的驻留和时间。「下界」限制最优值，不能直接执行。「保底」只比较同快照、同目标下明确列出的种子。「启发式」允许错过全局最优。形式化范围以 [Lean 定理对应表](lean/README.md)和[核验记录](lean/verification.txt)为准。下文的手工证明、独立穷举、同源差分、留出回放和探索性回放分别列出，样本命中率不能替代理论保证。

### 2.1　从逐页排程到两个端点

1. **单分界。** 固定恢复序和起始总保留量 $K$。把可保留的热页优先给前面的请求，第 $h$ 个前缀保留 $\min(K,R_h)$ 页，$P_h,R_h$ 分别是前 $h$ 项总页数、初始热页数。至多一项被部分保留。后方仍保留的页也占槽，故累计槽序号 $z_h=P_h+[K-R_h]_+$。
2. **给定 $K$ 的最早时刻。** 用 $H(z)$ 表示只看槽位释放与串行读页时第 $z$ 个虚拟位置的完成下界，前 $M$ 个位置为零。已排请求在 $a_i+u_i$ 成组释放 $n_i$ 个槽。于是
   $$a_{\pi_h}=\max\{a_{\pi_{h-1}},w_{\pi_h},(z_h-K)\delta,H(z_h)\},\qquad a_{\pi_0}=0.$$
   两项资源约束分别控制读量和槽位。递推逐坐标最早，某步缺少可用槽且无后续释放时该 $K$ 不可行。
3. **消掉 $K$。** 先分别用 $(P_h-R_h)\delta$ 和 $H(P_h)$ 放松两项，得到乐观时刻 $\bar a_h$。用对应槽供给 $Z(t)$ 反推带宽下端点 $L=\max(0,\max_h(P_h-\lfloor\bar a_h/\delta\rfloor))$，容量上端点 $U=\min(R_N,\min_h(R_h+Z(\bar a_h)-P_h))$。若 $L\le U$，选 $U$ 实现整条乐观轨迹。否则定理给出 $L=U+1$，只需比较这两个总量的可行轨迹，平局取较大者。页时对齐条件下区间不交错。
4. **从固定序到零等待。** $J=0$ 强制 $a_i=w_i$，按 $w_i$ 非降的 EDD 序必能表达该时间表。因此 $F(\mathrm{EDD})=0\iff J^\star=0$。若它为正，EDD 仍给出可行上界，尚需处理自由序。

[推导与旧实验](experiments/kv-replay/kv_experiments/kv_page_proof.md) · [固定序实现](experiments/kv-replay/kv_experiments/page.py) · [T1 独立最优核对及 T2 计时](experiments/redesign/theory/README.md)

| 子程序 | 推导与理论强度 | 实验支持 |
|---|---|---|
| `page.fixed` | 上述单分界、给定量最早轨迹及端点最优已有 Lean 对应定理。分组堆实现 $O(N\log N)$ 时间、$O(N)$ 空间，不展开每一页。 | 86,016 个有序三请求网格和 5,000 个随机指定序均与逐页参考一致。网格 3,872 次交错中 $U$ 胜 2,544、$L$ 胜 824、平 504。部分保留严格胜过最优整留整弃 2,560 次。 |
| `EDD-Exact` 的零等待分支 | 返回序配合固定序求解，判定全局零等待，Lean 覆盖零等待存在性及相容性。 | 网格 7,946 个可零等待，全部判定与逐页搜索一致。32 请求各 4,096 页，枚举保留总量 903.575 ms，端点法 0.147 ms，限该任务。 |
| `feasible_retention` | [给定恢复时间表](experiments/time-domain/timetable.py)先验返回时间、累计读量与容量，再求全部可行整数 $K$ 的区间。$O(N\log N)$，任意指定表须另验区间非空。[证明](experiments/time-domain/THEORY.md) | [32,568 张时间表、86,705 个保留总量](experiments/time-domain/results/timetables.json)与独立枚举零分歧，4,346 张可行。`waiting_area` 可另核等待面积。 |
| `minimum_capacity`、`maximum_page_time` | [资源边界](experiments/kv-replay/kv_experiments/frontier.py)固定热向量，最大页时的精确分数重建要求输入时钟为整数。利用零等待对增容、加速的单调性求阈值。区分非法输入、不可行和无上界。 | [54 个快照](experiments/lab/mechanisms.md)中 44 个在合法容量下界即准时，10 个仅增容无解。最大页时无界 41、有限正值 5、无正解 8。 |
| 同质单槽 | 全部 $n_i=M$ 且 $u_i=u$。首项占满容量，选 $\max(w_i,(M-r_i)\delta)$ 最小者，其余按返回序，已返回者可任意。交换论证得该特例自由序精确。 | [200 组全命中](experiments/kv-replay/kv_experiments/kv_page_proof.md)。持有时长不同时不能套用。 |

### 2.2　从固定序到精确前缀和后缀下界

对已排前缀 $\sigma$，只服务这些请求的最小等待记 $F(\sigma)$。追加 $i$ 的边际值 $\Delta_i=F(\sigma i)-F(\sigma)$ 沿完整路径求和恰得 $F(\pi)$。另算 $T_i$ 为 $\sigma i$ 末项可实现的最早时刻。**使 $F$ 最小与使 $T$ 最早的 $K$ 可能不同**。两者能共享待比较的端点和前缀记录，不能强行共用一条最优轨迹。

- [`PrefixEvaluator`](experiments/prefix-study/prefix_solver.py) 批量求所有 $F(\sigma i),T_i$，先提名最早恢复 $\arg\min T_i$ 和最早释放 $\arg\min (T_i+u_i)$，再比较不同提名。Lean 覆盖端点共享与候选支配。增量数据结构、复杂度及自由选序规则依赖另外的推导和实现核对。
- [T1/T2](experiments/redesign/theory/README.md) 的 229 棵完整前缀树上 3,795 个扩展、8,048 个固定 $K$ 记录均吻合，其中 11 个扩展的两项目标分离。另有 105,338 次同源重算差分。128 请求同一路径的全部候选 $F,T$ 从 1,819.563 ms 降至 27.464 ms，66.25 倍只对应批量求值。完整规划旧乐观版 38.755 ms、精确前缀版 53.357 ms。
- [逐页参考器](experiments/kv-replay/kv_experiments/oracle.py)枚举裁尾、交错读和空闲。[`page.exact`](experiments/kv-replay/kv_experiments/page.py)枚举排列调用固定序，代价阶乘，与主算法共享理论。[CP-SAT 参考](experiments/redesign/theory/cp_reference.py)在 32 个输入做 659 次查询，650 次最优、9 次指定量不可行，有预期目标的 646 次均吻合。它们用于核验，未作为在线选序器。

对同一前缀，记 $P,R,t$ 为总页数、热页数和乐观末时，$m_j=n_j-r_j$。删去其余后缀得到逐请求时刻下界
$$v_j=\max\{t,w_j,(P-R+m_j)\delta,H_\sigma(P+n_j)\}.$$
再独立排序缺页数和页数，前 $k$ 小的和限制第 $k$ 次恢复所需的累计读量和槽位，得到名次下界 $d_k$。两种方式约束同一批后缀等待。旧版取 $\max(\sum_j v_j,\sum_k d_k)-\sum_j w_j$，融合版改用 $\sum_k\max(v_{(k)},d_k)-\sum_j w_j$。再把较紧的时刻反馈给释放供给就得到时间域版本。前缀代价加任何合法后缀下界，均可约束**以该前缀开头**的完整解。

[时间域证明](experiments/time-domain/THEORY.md)与[逐前缀核验](experiments/time-domain/results/bounds.csv)给出同前缀下 **旧界 ≤ 融合界 ≤ 线性反馈界 ≤ 完整反馈界 ≤ 真实最小剩余代价**。141,678 个非终止前缀未见逆序或越界。新随机组 990 个首项中 752 个严格收紧，累计松弛量减少 37.56%。[限制提名后的第二步分数](experiments/time-domain/results/first_actions.csv)有 34 个超过自由后缀最优，不能用来剪掉未提名的分支。

<a id="orders"></a>
## 3　自由选序算法与同输入复算

**本节和第 4.1 节算法表的末列统一为「命中 OPT 的例数 / 900 例累计 $F$」**。左值越高越好，右值越低越好，最优参照为 **900 / 147552**。每例以输入自带的刻度计算，合计用于同集算法比较，不能换算成线上秒数。采用[五个种子的原始 fresh900](experiments/time-domain/refinement/results/fresh.csv)，35 例最优值为零。每个算法按**当前实现**生成顺序，再用 `page.fixed` 核对驻留和代价，故主动读门限不会改变这一列。复算沿用[独立核验过的 OPT](experiments/lab/validation.py)，[脚本](experiments/check_algorithm_index.py)不改动归档。

### 3.1　从规则排序到精确前缀与保底

[规则与旧算法](experiments/kv-replay/kv_experiments/policies.py) · [当前前缀实现](experiments/prefix-study/prefix_solver.py) · [Marginal 实现](experiments/redesign/cpu/scheduling_variants.py) · [配对插件](experiments/lab/planners) · [版本核验表](experiments/lab/validation/paired/summary.csv)

| 方法 | 从已有理论得到的决策 | 最强保证与边界 | 命中 / 累计 F |
|---|---|---|---:|
| `EDD-Exact` | 历史名 `D`。按返回时刻排序后精确求驻留。 | 给定序精确，零等待判定全局精确，正代价提供上界。 | 252 / 207252 |
| `MDD-Exact` | 历史名 `MDD`。虚拟读时钟 $s$ 下取 $\max(w_i,s+m_i\delta)$ 最小者，时钟推进 $m_i\delta$，最后调用固定序求解。 | 仅此排列精确。与 `MDD-Base` 共用顺序，驻留和执行规则有别。 | 261 / 205181 |
| `SPT` | 按初始缺页读时短者优先，后接固定序求解。 | 给定序精确，选序忽略持有时间。 | 27 / 453807 |
| `Greedy-SRPT` | 虚拟时钟下先在已返回者中选缺页最少的，否则在全体剩余项中选，再求固定序。 | 规则对照，不含逐页抢占的最优性保证。 | 30 / 454314 |
| `six-rule-adaptation` | 对 EDD、SPT、MDD、最短持有、最早单独释放、最早独立起读六条序列精算，按即时回放选最小。 | 只保证六候选中的即时回放择优，表中重新评价有序代价。 | 372 / 184174 |
| `E` | `page.solve` 先验 EDD 零等待，再以乐观恢复和释放双提名，比较当前时刻与两个后缀总和的较大者，最后精算。 | 正等待为启发式，旧归档也曾称 Ours。 | 664 / 153968 |
| `Marginal` | 精确 $T_i$ 双提名，仅按 $F(\sigma i)$ 选，去掉后缀项。 | 即时边际精确，选序启发式，仅保留零等待早退。 | 505 / 165312 |
| `NoReturnGuard` | 精确双提名，按 $F(\sigma i)$ 加旧后缀等待下界选。保留零等待早退。 | 早期精确前缀版 Ours 的正代价路径，无正代价保底。 | 664 / 153968 |
| `Ours` | 在上行完整计划与 EDD 完整计划间按 $F$ 择优，正代价平局取自由序。 | 当前正式方法，$F\le F(\mathrm{EDD})$。不保证优于 MDD 或闭环单调。 | 694 / 152270 |
| `E+guard` | 对 E 加同样的 EDD 保底，用于隔离精确前缀评分。 | 静态不劣于 E 和 EDD。本组与 Ours 代价逐例相等，规则仍可分离。 | 694 / 152270 |
| `Marginal+guard` | 对 Marginal 加 EDD 保底，与 Ours 对照后缀项。 | 静态不劣于 Marginal 和 EDD。 | 578 / 159502 |
| `MDD-Guard` | [在 Ours 上再比较 MDD-Exact](experiments/lab/methods.py)，平局保留 Ours。 | 静态不劣于两者，也不劣于 EDD。 | 699 / 152185 |

旧版 `page.lower_bound` 在空前缀计算按名次的读量和容量界，$O(N\log N)$，只输出数值。旧版 `E`、当前 `Ours` 与固定数目双提名的一步扫描为 $O(N^2)$ 时间、$O(N)$ 工作空间。单次 EDD/MDD 保底不改变这个量级。T1 的 4,024 个前缀中，2,324 个有正剩余代价，取大后的旧界有 2,124 个取等。可参考 [5,000 例随机验证](experiments/redesign/theory/README.md)和[前缀实验](experiments/prefix-study/README.md)。

### 3.2　收紧时间下界与两步前瞻

[`time_solver.py`](experiments/time-domain/time_solver.py) · [分层下界与反例](experiments/time-domain/THEORY.md) · [候选树实验](experiments/time-domain/README.md)

两步版本最小化两步叶的「精确前缀代价 + 后缀下界」，每轮只提交第一项，下一轮重算。除表中明确的保底，以下各方法只继承 EDD 零等待早退。固定深度下，旧界、融合界和线性界版本为 $O(N^2)$，完整界和三个 Return 版本为 $O(N^2\log N)$，工作空间 $O(N)$。

| 方法 | 相对父算法的改动 | 最强保证与边界 | 命中 / 累计 F |
|---|---|---|---:|
| `Fusion` | 对每个名次分别融合 $v_{(k)}$ 与旧 $d_k$，暂不回馈释放。 | 同前缀下界不弱于旧界，一步选序启发式。 | 664 / 153138 |
| `Time-Linear` | 用可预排归并的乐观释放下界 $\ell'_j\le v_j+u_j$，把已收紧的名次时刻反馈到后续槽供给。 | 同前缀下界不弱于 Fusion。 | 704 / 151029 |
| `Time-Full` | 显式排序 $v_j+u_j$，联合逐请求与按名次的两条乐观释放曲线。 | 同前缀下界不弱于 Linear。命中数反而略低，说明更紧的界不保证选序改善。 | 700 / 151601 |
| `Old-2` | 双提名，旧界前瞻两步。 | 只比较候选树中的叶。 | 752 / 149851 |
| `Linear-2` | 双提名，Time-Linear 前瞻两步。 | 限定深度的启发式。 | 774 / 149210 |
| `Full-2` | 双提名，Time-Full 前瞻两步。 | 限定深度的启发式，仍可能漏首项。 | 777 / 149126 |
| `Return-2` | 在 Full-2 每层补上最早返回者，去重后每轮最多 9 个两步叶。 | 扩大候选集，不能保证胜过 Full-2。 | 808 / 148763 |
| `Return-Guide` | 保留 Return-2 的选择路径。用 EDD 初始化上界，遇到有改善可能的叶就按返回序补全，记住最佳完整解。 | 静态不劣于 Return-2 和 EDD。 | 816 / 148678 |
| `Return-Roll` | 直接按叶的 EDD 补全精确代价选路径，下界用于破平局。上轮补全仍可在下轮构造。 | 各轮最佳补全代价不升，最终不劣于 EDD。 | 760 / 152100 |
| `Return-2 / Linear` | [在三提名树中换用线性叶界](experiments/lab/methods.py)。 | 线性界两步探索，选序无保底。 | 805 / 148843 |

在新随机 180 例上，穷尽双提名树最多命中 160 例，三提名树最多 169 例。Full-2、Return-2、Return-Guide 实际为 157、164、166。**提名覆盖本身会限制上限。** 如 $M=2,\delta=1$，$A=(2,2,1,2)$、$B=(1,0,0,1)$、$C_j=(1,0,5+j,1)$，$0\le j<m$。三种提名在首步都选 B，最小代价 $3+m$，先 A 仅需 4。$m=100$ 时为 103 对 4，增大 $m$ 可使比值无界。此结论针对上述受限规则，其他保底或改进方法需分别分析。

### 3.3　扩大候选或修复完整顺序

[首次错失分析](experiments/time-domain/refinement/results/first_misses.csv)在 1,468 个旧例中找到 Return-2 的 75 次失败。63 次在第一次丢失全部最优延拓时就没有提名任何最优下一项，其中 33 次最优下一项全都没有热页。增加热页提名只能解决一部分，另一条路是直接修复已生成的完整顺序。

[窗口与束搜索实现](experiments/time-domain/refinement/search.py) · [原始实验](experiments/time-domain/refinement/README.md) · [组合与读门限](experiments/lab/methods.py)

| 方法 | 从父算法得到的改动 | 最强保证与边界 | 命中 / 累计 F |
|---|---|---|---:|
| `Head-W3` | 在 Return-2 的首个三项窗口枚举排列，每次重算完整顺序驻留。 | 只接受严格改善，不劣于 Return-2。 | 833 / 148334 |
| `Full-W3` | 以 Full-2 为种子，从左到右各扫一次连续三项。 | 不劣于 Full-2。 | 870 / 147965 |
| `Return-W3` | 以 Return-2 为种子逐窗扫描，第一窗等价于 Head-W3。 | 不劣于 Head-W3 和 Return-2，单遍无局部最优保证。 | 874 / 147879 |
| `Beam-2` | 三提名扩展，每层按前缀代价加完整界保留两条路径，末尾与 EDD 比较。 | 对 EDD 保底，宽度截断可能丢全局解。 | 828 / 148504 |
| `HotBeam-2` | 在 Beam-2 中增加热页数最大的正热候选。 | 对 EDD 保底，路径改变后可能输给 Beam-2。 | 837 / 148228 |
| `HotBeam-W3` | 对 HotBeam-2 的胜出完整计划扫一次三项窗口。 | 不劣于 HotBeam-2。 | 882 / 147741 |
| `Ours + Head` | 修订版 Ours 后只优化首个三项窗口。 | 不劣于当前 Ours。旧种子结果为 728 / 151344。 | 746 / 150539 |
| `Head-W3 / Linear` | 以 Return-2 / Linear 为种子修复首窗。 | 不劣于该线性版本。 | 830 / 148397 |
| `Ours + JIT0` | 仅在 Ours 的 $F=0$ 时，设置独立起读门限 $[w_i-m_i\delta]_+$。 | 有序评价不变，门限可能妨碍执行。旧闭环 6678.660 秒。 | 694 / 152270 |
| `Return-Guide + JIT0` | 对 Return-Guide 加相同的零代价门限。 | 有序评价不变。旧闭环 6410.442 秒。 | 816 / 148678 |

每个三项窗口至多额外精算 5 个排列，$N\ge3$ 时全扫至多 $5(N-2)$ 次。首窗额外 $O(N\log N)$，全扫或固定宽度束搜索 $O(N^2\log N)$ 时间、$O(N)$ 工作空间。JIT0 的两条旧闭环数字来自[首版 122 条件](figures/comparison/data/cells.csv)，其原方法分别为 6681.583、6416.722 秒，执行版本详见第 6 节。

<a id="limits"></a>
## 4　把原顺序作为时间条件，直到可证明最优

[逐步推导与证明](DERIVATION_PACKAGE.md) · [求解器说明与复现](experiments/time-domain/certified/README.md) · [逐例移位与证书](experiments/time-domain/certified/results/comparison.csv)

### 4.1　保留余序，精确挑选或只试一次移位

从一个完整顺序 $\rho$ 抽走 $j$，其余请求相对次序固定。用[`insertion_bounds`](experiments/time-domain/certified/relocate.py)计算余序第 $h$ 项单独的乐观时刻 $b_h$。插在前 $k$ 项之后时，求 $j$ 最早可达的下界 $t_k$，此时不能依靠 $j$ 自己释放的槽。对于其后的项，加入 $j$ 的读量、容量和最早可能释放，得到相应下界 $c_h$。因此

$$L_{j,k}=\sum_{h=1}^{k}b_h+t_k+\sum_{h=k+1}^{N-1}\max(t_k,c_h)-\sum_i w_i\ \le\ F(\rho_{j\to k}).$$

下界不低于当前最好代价时，该位置不可能严格改善。用单调扫描、前缀和和二分可筛查全部 $(N-1)^2$ 个不同替代序。**该界只约束保持余序的插入。** 例见 [fresh900 第 48 例推导](DERIVATION_PACKAGE.md)，请求 3 各插入下界为 122、103、118、152、143、197，实际精算第二个位置把 177 降到最优 154。下界 103 不能直接报成可执行代价。

| 方法 | 入口和种子 | 最强保证与开销 | 命中 / 累计 F |
|---|---|---|---:|
| `Relocate-1` | [插件](experiments/time-domain/certified/Relocate-1.py)以当前 Ours 为种子，`improve(..., limit=1)` 试最小下界，平局先选短移动。 | 最多额外精算一次，只接受严格改善，$O(N^2\log N)$ 时间、$O(N)$ 空间。未保证选中实际最佳移位。 | 750 / 150317 |
| `First-Read` | [插件](experiments/lab/planners/First-Read.py)只在读序投影改变首个当前缺页请求、即时恢复代价也严格下降时采用新序。 | 对原 Ours 的有序与即时等待同时保底。软保留执行中的实际首批仍受准入和抢占影响。 | 694 / 152270 |
| `Chain-Read` | [插件](experiments/lab/planners/Chain-Read.py)以 Ours 为种子，以相邻容量冲突收紧移位界，再对固定末次读序做至多两轮恢复序投影。 | [链式移位](experiments/time-domain/read-order/chain_read.py)与[读序投影](experiments/time-domain/read-order/read_order.py)只接纳严格改善。静态保证不覆盖在线重排。[校准闭环](experiments/lab/screen/README.md)累计多等 1.19%。 | 805 / 149285 |
| `Read-Guard` | [插件](experiments/lab/planners/Read-Guard.py)在 Ours 和 Chain-Read 的中间计划中择优，至多两轮投影。 | [接纳规则](experiments/time-domain/read-order/read_guard.py)要求有序代价、即时等待严格下降且不增加读页，仍有两项闭环退化。 | 780 / 150498 |
| `Area-Guard` | [插件](experiments/lab/planners/Area-Guard.py)对移位和至多两轮读序投影做[等待面积检查](experiments/time-domain/read-order/area_guard.py)。 | 要求有序、即时累计等待严格下降，升序恢复时刻的各前缀和均不高于 Ours。保证针对给定快照。 | 733 / 151552 |
| `Read-only` | [插件](experiments/lab/planners/Read-only.py)从 Ours 提取末次读序，调用一次 [project](experiments/time-domain/read-order/read_order.py) 映回恢复序。 | 不做移位，只接受有序代价严格下降的候选，平局保留原解。 | 707 / 151961 |
| `improve` | 当前 Ours 出发，取消试算上限，按下界从小到大精算，直到剩余位置都不可能改善。 | 一轮内全邻域最优。额外精算 $q$ 次，时间 $O((N^2+qN)\log N)$，候选队列最坏 $O(N^2)$。 | 819 / 148870 |
| `Relocate` | 用 [`descend`](experiments/time-domain/certified/relocate.py) 从当前 Ours 反复做上行最佳移位。 | 代价严格下降，有限排列保证终止。最终任意单项移位都不能改善。总成本须累加所有轮次。 | 851 / 148420 |
| `HotBeam-W3 + Relocate` | 换成热页束搜索和窗口修复给的初始解，执行相同下降。 | 单项移位局部最优，受初始解影响。距全局合计仍差 133。 | 888 / 147685 |

**为什么还需要全局算法。** 第 1 节的四请求例子，ABCD 的 $F=18$，单项移位或交换任意两项都变差，但 CDBA 为 16。只沿严格改善的邻域前进会停在 18。这个反例也可用于验证其他人的新算法是否能跨过局部最优。

**一般问题的难度。** 原稿命题 1（本地论文文件 `kv-resumption.zh-CN.md`）把单机总拖期问题归约到全冷、容量充足的特例。令 $n_i=p_i$、$r_i=u_i=0$、$w_i=d_i$、$\delta=1$、$M=\sum_i p_i$，则每项等待为 $[c_i-d_i]_+$。即使允许交错读，按末页完成顺序从零紧排也不会推迟任何请求的读完时刻。因此在页数二进制编码下，一般自由序优化为 NP 难。阶乘级是下述实现的最坏搜索规模，归约没有证明所有精确算法都必须枚举全部排列。

<a id="online"></a>
### 4.1.1　只用当前快照的在线重排

以下方法都用返回剩余时间和占用估计，沿用主算法的软保留、返回触发和读序保护。时间 $O(N^2)$、空间 $O(N)$，不使用后续轮次。保证只覆盖本轮输入。新方法均为探索版。

| 注册名 | 从原计划得到候选 | 保证与边界 | 命中 / 总 F |
|---|---|---|---:|
| `Lazy-Prefix` | [插件](experiments/lab/planners/Lazy-Prefix.py)只核验最早恢复和最早释放两项的保留端点。首次不能确认时重建完整前缀。 | 与 Ours 逐项同解，最坏有一次重建成本。 | 694 / 152270 |
| `Endpoint-Front` | [插件](experiments/lab/planners/Endpoint-Front.py)在首个当前缺页位置检验正文式（18）的两个事件，用同一端点给前缀和后缀定价，保留原余序。 | 最多精算一条新序。每个恢复名次不晚，有序与即时总等待严格降且 $K$ 不降才更改。 | 694 / 152162 |
| `Endpoint-Path` | [插件](experiments/lab/planners/Endpoint-Path.py)在所有双提名分歧处按双端点后缀界重排整条路径，最后与原计划比较。 | 只接受 $F$ 严格改善。更紧的下界不保证闭环更优。 | 740 / 149938 |
| `Rank-Path` | [插件](experiments/lab/planners/Rank-Path.py)保留逐秩合并和首个释放下界，将双端点记录替换为一条乐观记录。 | 其余与 Endpoint-Path 相同，用于隔离保留端点的增益。 | 740 / 149938 |
| `Keep-Due` | [插件](experiments/lab/planners/Keep-Due.py)按原保留截点算 $w_i+(n_i-k_i)\delta$，试稳定重排与仅提首项。 | 至多多算两序，严格降 $F$ 且保留总量 $K$ 不降才更新。 | 718 / 151805 |
| `Head-Read` | [插件](experiments/lab/planners/Head-Read.py)把第二个或余下缺页最少者提到首个缺页者之前。 | 至多两序，要求 $F$ 与即时回放等待都严格降，$K$ 不降。 | 715 / 151925 |
| `Pair-Read` | [插件](experiments/lab/planners/Pair-Read.py)只提第二个缺页者。 | 至多一序，$F$ 不升、$K$ 不降，双平局比较预计释放和页数。 | 716 / 151960 |
| `Cut-Online` | [插件](experiments/lab/planners/Cut-Online.py)在同一 Lazy-Prefix 计划上独立做 Keep-Due 和 Head-Read，按 $F$ 取小，平局取前者。 | 至多四序，$F$ 不高于两者，$K$ 不低于 Ours。闭环可能退化。 | 735 / 151509 |

### 4.2　放开余序，利用原时刻证明还可能省多少

[`certified_solver.optimize`](experiments/time-domain/certified/certified_solver.py) 先从完整可行计划取得上界 $U_0$，默认允许反复移位。搜索向所有合法下一项开放，用以下规则排除不可能严格改善的延拓。这里的 $U_0$ 是等待上界，区别于第 2 节的保留量端点。

| 算法或部件 | 从理论得到的操作 | 作用与限制 |
|---|---|---|
| 子集读量下界 | 在精确个体最早时刻 $T_i$ 之上计入串行读量，利用前缀容量端点限制最终保留量，对剩余集 $D$ 按读时排序做动态规划。 | $O(\lvert D\rvert^2)$ 时间、$O(\lvert D\rvert)$ 空间同时覆盖全部子集，处理热请求掩盖冷请求串行等待的问题。 |
| 大请求互斥下界 | 对 $2n_i>M$ 的请求取 $h_i=(n_i-M/2)\delta$，扩大占用区间到 $[a_i-h_i,a_i+u_i+h_i)$。两两互斥，放松为可抢占单机，用最短剩余时间优先求界。 | 与子集界、时间域界取大，避免重复计算等待。这里只求虚拟机下界，与 `Greedy-SRPT` 对照策略分开。 |
| 首个提前者投影 | 若 $J<U_0$，至少有一个 $a_j<\bar a_j$。按原计划可提前余量降序列出候选，首个提前者必须早于原时刻，列表中更早者均不能提前。把每个情形的必要条件投影到各可能首项，取覆盖全部情形的下界。 | `conditioned=True` 共用一棵树。固定列表只用于分情形，实际次序自由。投影预处理最坏 $O(N^3)$ 时间、$O(N^2)$ 空间。`"split"` 分树，`False` 关闭该界。 |
| 双轨支配、对称与全热剪枝 | 同一搜索情形、同已排集合、同容量上限 $C$ 时，分 $C,C+1$ 有效轨比较累计代价、末时和各时刻累计释放页数。交换同属性请求消除对称。若能保证全热请求在最优端点完整保留却被迫晚于返回，可提前它而严格改善。 | 支配须对相关轨迹同时成立。仅比较当前 $F$ 不足以删分支。全热剪枝只排除全局非最优分支。 |
| `optimize` | 用优先队列展开前缀，按原时钟精算完整可行解，保留未排除部分的最小下界。 | 始终有 `lower ≤ OPT ≤ plan.cost`，差即当前可进一步节省的上限。`optimal=True` 才证明该快照全局最优。最坏阶乘级前缀，时间与内存均可能很大。 |

**证明与实测分开看。** 这里的移位界、搜索完备性和支配规则有[数学推导](DERIVATION_PACKAGE.md)及[回归测试](experiments/time-domain/certified/test_certified.py)，尚无对应 Lean 形式化。以下采用[原序归档](experiments/time-domain/refinement/results/plans.csv)中的旧 Ours。它与当前种子不同，故 fresh900 的 850 与上表 851 均保留。

| [既有最优参照](experiments/time-domain/certified/results/summary.csv) | 旧 Ours → 反复移位 | HotBeam-W3 → 反复移位 | 全局求解命中 | OPT 合计 |
|---|---:|---:|---:|---:|
| random180 | 134 → 172 | 176 → 177 | 180 / 180 | 30774 |
| stress288 | 261 → 288 | 288 → 288 | 288 / 288 | 32615 |
| archive1000 | 929 → 989 | 990 → 996 | 1000 / 1000 | 9213 |
| fresh900 | 664 → 850 | 882 → 888 | 900 / 900 | 147552 |

- 2,368 个 2–6 请求快照，四配置共 9,472 次全局求解均闭合并与参考一致。固定 HotBeam-W3 起点、关闭移位后，普通搜索、分树、投影总展开为 5,703、8,550、5,523。投影相对普通搜索少展开约 3.2%，有额外开销。仅看 fresh900，两者用时分别约 972 和 736 ms，减少节点未带来总耗时下降。
- [244 个独立预热快照](experiments/time-domain/certified/results/trace_summary.csv)在 32 次展开预算内证明 201 个最优，其中 188 个初始为零、13 个为正。12 个快照由移位改善，181,283 个候选仅精算 364 个。其余 43 个预算内未闭合，不能计为已证最优或确定失误。
- [加深到最多 65,536 次展开](experiments/time-domain/certified/results/deeper.csv)后，全部 60 个 8 请求和 84 个 16 请求快照获证，含 33 个正代价。实际最多展开 12,309 次。该子集不能代表更大并发的完整搜索成本。

<a id="replay"></a>
## 5　闭环、执行消融与实机结果

### 5.1　正式主结果与选型依据

[正式报告](experiments/lab/RESULTS.md) · [协议和样本](experiments/lab/DESIGN.md) · [选型锁](experiments/lab/selection/lock.json) · [交互对照表](experiments/lab/overview/index.html)

三个来源共 4,021 个互斥测试会话、24,126 个转换。每次仅使用当前可见信息，在 CPU 模拟器中按六轮执行，模拟事件钟不计 Python 规划墙钟。以下均相对九个外部方法中各来源、各协议累计等待最低的 MDD-Base。降幅 $100(1-\sum J_{\rm Ours}/\sum J_{\rm control})\%$ 按等待量加权，胜平负以 Ours 为主体逐条件统计。协议会复用会话，不能把条件数当独立样本数。

| 六轮协议 | Copilot | FreeInferenceXL | TraceLabXL | Ours 合计少等 | 胜 / 平 / 负 |
|---|---:|---:|---:|---:|---:|
| [P1a，12 会话资源交叉](experiments/lab/transfer/results/ba60ff8747c1/summary.csv) | 12.78% | 21.21% | 6.14% | **12.95%** | 32 / 45 / 4 |
| [P1b，8–20 会话固定容量](experiments/lab/transfer/results/ba60ff8747c1/summary.csv) | 10.58% | 25.99% | 3.70% | **11.45%** | 133 / 183 / 8 |
| [P1c，8–64 会话相对容量](experiments/lab/results/formal-p1c/2fa7a8bc7045/summary.csv) | 9.21% | 19.81% | 1.02% | **9.14%** | 45 / 148 / 4 |
| [P1d，128 会话七档资源](experiments/lab/results/formal-p1d/804bd6a46927/summary.csv) | 3.58% | 15.04% | 3.03% | **3.90%** | 24 / 38 / 1 |

P1c 共同排除 1 个最大单请求放不下的条件。P1d 有 38 个条件双方均零，唯一落后的条件为 Copilot 第二包半速、0.75 倍容量，多等 12.16%。不同协议混合了不同会话与资源，不能外推单调趋势。

**为什么保留 Ours。** [单进程校准](experiments/lab/selection/timing.csv)在 Copilot 128 请求、第六轮、半容量的一项输入上测三次中位数。Ours 49.33 ms、MDD-Guard 35.31 ms、Return-Guide 788.16 ms、Return-W3 780.73 ms、HotBeam-W3 873.09 ms。预定离线预算为 100 ms。通过筛选的前两者按来源等权的相对等待为 0.846478、0.846744，值越低越好。两者很接近，不能据该计时认定增加一次比较能加速。选型后[补充 81 条件](experiments/lab/results/supplement-search/829fce5b07b9/summary.csv)相对 Ours，MDD-Guard、Return-2、Return-Guide、Return-W3、HotBeam-W3 分别多等 0.024%、0.421%、0.420%、2.184%、1.821%。

### 5.2　收益能归给哪一步

P2b 在 P1c 和 P1d 的 260 个条件上配对，对齐执行开关后只换指定部件。[选序对照](experiments/lab/results/formal-matched/5e882be5b683/summary.csv) · [执行对照](experiments/lab/results/formal-execution/088ff87417ea/summary.csv)

| 对照方法 | 相对 Ours 改动 | Ours 少等 | Ours 胜 / 平 / 负 |
|---|---|---:|---:|
| `MDD-Exact` | 换为虚拟读时钟序，仍精算驻留 | 0.775% | 32 / 209 / 19 |
| `Marginal+guard` | 去掉后缀项，保留 EDD 保底 | 0.419% | 30 / 215 / 15 |
| `E+guard` | 使用旧乐观评分，保留 EDD 保底 | 0 | 0 / 260 / 0 |
| `NoReturnGuard` | 取消正代价保底 | 0.012% | 1 / 259 / 0 |
| `NoRefresh` | 工具返回且仍缺页时不触发这次重排 | 0.128% | 23 / 226 / 11 |
| `NoProtection` | 关闭前序读页保护，允许需求越过前序 | 3.300% | 71 / 186 / 3 |

**可支持的结论。** 整套策略在正式协议上有收益，执行保护在这组消融中影响最大。改变任一步会改变后续状态，各行不可相加。精确前缀与 E+guard 在 [1,560 个同状态快照](experiments/lab/results/formal-same-state/2ef1de42332f/summary.csv)、fresh900 和 10,000 个原随机例的有序代价均逐例相同。[30,000 个临界例](experiments/lab/validation/boundary/117e2b5e771b/manifest.json)中 Ours 为 225 胜、29,770 平、5 负，累计只少 408 刻度。精确前缀的数学保证强于乐观估计，尚无证据把主表降幅单独归给它。

**静态与执行的差距。** [546 个 256–1,024 请求的独立快照](experiments/lab/results/formal-ordered/7ab40dece34a/summary.csv)上 Ours 相对 MDD-Exact 的有序 $F$ 合计少 0.0218%，163 胜、308 平、75 负。MDD-Guard 为 163 胜、383 平、0 负。XL 的高并发池含已见数据。该表不能代表千会话闭环。

[机制核查](experiments/lab/mechanisms.md)使用 P1b 的 1,944 个独立预热状态。全热 1,038 个，单项已迟 857 个，联合带宽冲突 2 个，容量冲突 9 个，需读且可准时 38 个。固定 MDD 顺序，精确驻留相对 LRU 裁尾在 Copilot、FreeInferenceXL、TraceLabXL 各 648 个状态中严格改善 266、138、72 次，累计分别少等 1.106%、5.083%、0.470%。54 个每项人工保留一页的三请求窗口，324 个固定序代价全部核对一致，Ours 命中 53 个。

- **证书兑现。** 在 38 个有读量的零等待证书中，强制逐页、软保留逐页、软保留批 4、批 16、整段读取分别兑现 38、38、37、34、31 个。受阻时将投机预读缩至可容纳页数，批 16 诊断恢复至 38 个。此改动未进入主协议。
- **实机边界。** [P3a 的 Copilot 文件回放](experiments/lab/p3a_scale/README.md)在 128 会话单波次三轮合计下，Ours 比 A 少等 38.47%，比 MDD-Base **多等 9.04%**。36 次来宾进程读字节计数均为零，无法据此确认物理盘吞吐收益。[旧 GPU](experiments/redesign/gpu/README.md)只有 2/1,943 次规划同时有多个缺页请求。[P3b 同引擎单波](experiments/lab/p3b_scale/README.md)在 128 会话、文件齐备后，首次观察到 61 个同时缺页请求。Ours 从应返回到首词元的累计时间比 MDD-Base 多 10.52%，比 Native 多 6.13%，比 TripleKV-Oracle 少 4.96%。只有一次重复，部分输出不同。[六轮服务器方案](experiments/lab/P3.md)仍需实测。

### 5.3　原序移位的闭环收益与代价

**探索组，使用已见数据。** LMCache 34、FreeInference 44、TraceLab 44 条件，各六轮。统一采用修订版 Ours 执行器，`paired`、软保留、批长 16、缺页返回重排、读序保护、无额外读门限。[逐条件结果](experiments/time-domain/certified/results/controls_cells.csv) · [配对汇总](experiments/time-domain/certified/results/controls_summary.csv) · [单进程计时](experiments/time-domain/certified/results/timing.csv)

| 方法 | LMCache 秒 | FreeInference 秒 | TraceLab 秒 | 合计等待秒 | 相对 Ours 胜 / 平 / 负 |
|---|---:|---:|---:|---:|---:|
| Ours | 180.028 | 2689.383 | 3219.333 | 6088.745 | 0 / 122 / 0 |
| Return-W3 | 179.992 | 2630.103 | 3218.457 | 6028.551 | 6 / 108 / 8 |
| HotBeam-W3 | 180.080 | 2609.909 | 3218.457 | 6008.445 | 8 / 107 / 7 |
| Relocate-1 | 179.992 | 2465.243 | 3218.457 | 5863.691 | 8 / 109 / 5 |
| Relocate | 179.992 | 2463.548 | 3218.457 | 5861.996 | 7 / 108 / 7 |

Relocate-1 合计少等 **225.054 秒，约 3.70%**。18,623 次规划额外精算 1,552 次，接受 391 次。完整移位再省 1.695 秒，却精算 196,182 次。按每条件三次规划墙钟中位数求和，Ours、Relocate-1、Relocate 分别为 3.928、8.641、31.230 秒。模拟等待未计这些开销。

收益集中在 FreeInference 的两个半容量条件，两者分别少等 101.830、95.265 秒，同时 P99 各增加 12.4085、4.491 秒。全部 122 个条件中 P99 有 5 降、113 平、4 升。现有证据支持将单次移位作为进一步评测的候选，不能据此替换正式主方法或宣称新来源、GPU 和尾延迟普遍改善。

### 5.4　新候选先做低成本初筛

从本文件中的注册名定位实现，按[同一校准协议](experiments/lab/screen/README.md)只追加候选。未接入的构造注明未测。以下是探索结果，保留正式选型锁。降幅按 18 个六轮条件累计等待计算，负数表示多等。

| 方法 | 最优命中 / 900 | 相对 Ours 降幅 | 相对 MDD-Base 降幅 | 128 请求规划中位数 |
|---|---:|---:|---:|---:|
| [Relocate-1](experiments/lab/screen/1d7f04e4caee3ca4/summary.csv) | 750 | −0.79% | 13.66% | 96.85 ms |
| [Chain-Read](experiments/lab/screen/9d1e9e5476c4f0c8/summary.csv) | 805 | −1.19% | 13.32% | 121.83 ms |
| [Read-Guard](experiments/lab/screen/9e829029373d8e80/summary.csv) | 780 | −1.33% | 13.20% | 106.54 ms |
| [Area-Guard](experiments/lab/screen/718d951a0d6e5a5e/summary.csv) | 733 | −0.67% | 13.76% | 104.02 ms |
| [Read-only](experiments/lab/screen/2f93d46df86b2110/summary.csv) | 707 | −1.18% | 13.32% | 31.53 ms |
| [First-Read](experiments/lab/screen/608adb55be0fb69a/summary.csv) | 694 | +0.0035% | 14.34% | 46.17 ms |
| [Lazy-Prefix](experiments/lab/screen/4cfdb6576bd60c95/summary.csv) | 694 | 0.0000% | 14.34% | 19.63 ms |
| [Keep-Due](experiments/lab/screen/75f26eff2cb8dba9/summary.csv) | 718 | +0.0327% | 14.36% | 21.03 ms |
| [Head-Read](experiments/lab/screen/c99a07c06bd2b2c8/summary.csv) | 715 | +0.0117% | 14.35% | 30.83 ms |
| [Pair-Read](experiments/lab/screen/999bf7b1ff2750cc/summary.csv) | 716 | +0.0052% | 14.34% | 21.80 ms |
| [Cut-Online](experiments/lab/screen/b9331a77034147ca/summary.csv) | 735 | +0.0385% | 14.37% | 22.29 ms |
| [Endpoint-Front](experiments/lab/screen/e981e534f61644ad/summary.csv) | 694 | +0.0028% | 14.34% | 21.91 ms |
| [Endpoint-Path](experiments/lab/screen/716014617698acba/summary.csv) | 740 | −0.0133% | 14.33% | 69.77 ms |
| [Rank-Path](experiments/lab/screen/d5ce16502ea17195/summary.csv) | 740 | −0.0133% | 14.33% | 58.27 ms |

前三者相对 Ours 都是 3 胜、13 平、2 负。两次退化都在 FreeInferenceXL、32 会话、0.5 和 0.75 倍容量。Area-Guard 为 2 胜、15 平、1 负，半容量仍多等 22.42 秒。§5.3 的旧实验与这里的来源、样本、资源组合不同，不能合并。计时只用一个快照，需在独占环境复核。

<a id="history"></a>
## 6　外部基线、历史别名与执行版本

### 6.1　九种外部对照

外部方法按[本地适配说明](experiments/kv-replay/kv_experiments/PAPER_BASELINES.md)、[策略实现](experiments/kv-replay/kv_experiments/paper_policies.py)和[执行器](experiments/kv-replay/kv_experiments/simulator.py)解释。下表都是对照机制，没有从本项目固定序定理继承全局保证。数据为[正式 P1d 汇总](experiments/lab/results/formal-p1d/804bd6a46927/summary.csv)的 ALL 行，63 个 128 会话条件，六轮累计等待秒数，Ours 同口径为 **51864.340**。这里只评价共同模型中的实现。

| 方法 | 本地如何作决策 | P1d 累计秒 |
|---|---|---:|
| `MDD-Base` | 逐项最小化虚拟读时钟下的修正到期时刻，不附加固定序最优保留。 | 53971.087 |
| `A` | LRU。返回后按需读，缺空间时从最久未用的等待前缀裁尾。 | 423396.800 |
| `TripleKV-Oracle` | 用真实本次返回时间触发读提示，需求和预取分队列，保留分块顺序、类别优先级、类内 LRU 和超时。 | 4128638.408 |
| `Nalar` | 优先裁掉空闲期长于完整恢复时间的等待会话，必要时回退 LRU。 | 3832177.097 |
| `CacheWise` | 优先驱逐最晚复用前缀的尾页，配合独立 JIT 读定时。 | 1338776.070 |
| `RR-Evict` | 持久游标在可驱逐会话中轮转，每次裁一页。 | 2983951.203 |
| `TokenCake` | 以两倍恢复时长作提前量，分批预约至多一半缺口，给已到期需求留空间。 | 4145623.129 |
| `Continuum` | 比较热页重读收益和等待期间的驻留成本，在立即到期和保留至返回间择一。 | 3774843.429 |
| `MIA-style` | 按损失估计在多组合法受害者和预取方案间择优，计入单通道占用，净收益为正才改选。 | 3941168.659 |

[TripleKV 对齐实验](experiments/lab/triple_alignment/README.md)只验证 1,560 个快照首步预取及保护决策。`Oracle` 在此指返回时刻真值，与能证明全局最优的 OPT 参考器含义不同。 [P3b 单卡入口](experiments/lab/p3b_scale/README.md)中 `Native`、`TripleKV`、`MDD` 分别映射到 `A`、`TripleKV-Oracle`、`MDD-Base`。在旧 CPU 归档里，`MDD` 则指 `MDD-Exact`，跨目录调用时请用完整名称。

### 6.2　旧版算法和专用对照

| 名称 | 与主线的关系和理论强度 | 对应实验，限各自行内比较 |
|---|---|---|
| 整段预留双事件 → 分页双事件 | 旧版按整段预留推算就绪与释放，分页版按实际占槽与分组释放更新双事件。两者选序均为启发式。 | [598 个旧输入](experiments/kv-replay/kv_experiments/kv_page_proof.md)用相同逐页模拟器执行，有 OPT 的前 360 例从 337 命中提高到 350，另三组无 OPT。 |
| `B` | 各请求独立在 $[w_i-(n_i-r_i)\delta]_+$ 开读，不协调共同资源。 | [旧 e2](experiments/kv-replay/kv_experiments/results/e2.csv)中 closed、批 1、soft、u_factor=1，各 108 条件。A、B、C、D、E 累计分别为 636.892、547.322、443.210、369.905、198.448 秒。 |
| `C` | [旧 PR Rust 桥](experiments/kv-replay/kv_experiments/policies.py)以同一等待和传输估计做边际决策。依赖 `KV_LEGACY_BRIDGE` 或默认桥程序。 | 上行同协议 443.210 秒。[逐条件差异](experiments/kv-replay/kv_experiments/results/legacy_paired_ms.csv)同时改变多项机制。 |
| `EDD` | 只按返回序立即读，普通未保护驻留。与 D 的精确驻留分开。 | [旧版回放](experiments/kv-replay/kv_experiments/REPORT.md)中 12 并发、临界容量、实测带宽下的三包分别为 70.016、0、411.096 毫秒。全部 108 条件中 E 对其 61 胜、39 平、8 负。 |
| `D-whole` | 把 D 部分保留的请求直接清零，未重新求整留整弃最优。 | [162 个单轮执行对照](experiments/lab/mechanisms.md)中相对 D 有 44 次更差、118 次持平。 |
| `D-JIT` | 保留 D 的精确驻留 $k_i$，把读门限推至 $[w_i-(n_i-k_i)\delta]_+$。 | 同组 162 次全平。历史 E 相对 D 有 51 次更好、111 次持平。 |
| `EAGER-LFD` | 全冷、私有、单次使用、页对齐共同域内，按窗口截止逐页读，满时等释放。只在此域比较可行性与阈值。 | [1,000 个窗口](experiments/kv-replay/kv_experiments/results/eager_windows.csv)有 174 可行、826 不可行。可行性、容量和带宽边界与固定序法一致。 |
| `MORI` | [原版接口对接记录](experiments/kv-replay/kv_experiments/results/mori_protocol.json)使用原调度服务和协议后端，显式释放。 | 仅协议验证，缺同引擎端到端等待数据，未纳入九基线。 |

### 6.3　同名结果的取用规则

- [旧归档](experiments/kv-replay/kv_experiments/REPORT.md)曾用 Ours 指 `page.solve` 即 E。[首轮](experiments/frozen-v1/README.md)和[首版静态对照表](figures/comparison/data/exact.csv)中的 Ours 是精确前缀、仅零等待早退版。fresh900 上两者均为 664 / 153968，但算法不同。[修订版](experiments/lab/validation/summary.csv)增加正代价 EDD 保底后为 694 / 152270。
- [旧版 1,000 例复核](experiments/lab/AUDIT.md)用 `page.replay` 就绪即恢复，E 命中 934，当前 Ours 命中 943。第 4 节 archive1000 的旧 Ours 为有序代价命中 929。两种目标不可并排当作同一排行榜。
- [首版 34 方法闭环明细](figures/comparison/data/cells.csv)按 `method` 汇总 `J_us`，各 122 条件。[修订版](experiments/redesign/cpu/refresh_results.md)合并返回序保底、缺页返回重排、前序读页保护后，Ours 从 6681.583 到 6088.745 秒。若引用单一机制，使用第 5.2 节的配对数据。

<a id="maintain"></a>
## 7　新增或修改算法时同步维护

**本文件是团队取用入口。** 新算法、插件、关键变体或改变结果的修订，随实现更新对应章节。保留旧版本、旧数据和比较口径。尚无实测时写「未测」及缺少的验证，尚无证明时写「启发式」或「待证」。初版可先登记，获得证据后更新同一条目。新结果不自动改变[正式选型](experiments/lab/selection/lock.json)。

### 可直接复制的条目

```markdown
| 方法 | 从父算法到本方法的关键一步 | 理论保证和边界 | 命中 / 累计 F |
|---|---|---|---:|
| `方法注册名` | 父算法、沿用定理、新决策、必要条件 | 保证对象、最坏开销、失败情形 | 未测 |

#### 方法注册名 · 版本或日期 · 探索 / 已验证 / 正式 / 已归档

- 取用入口 — 实现和测试链接，调用命令，输入输出、单位、默认参数、依赖与执行开关。
- 推导 — 从哪条定理或反例出发，具体改了什么，给公式或伪代码，说明平局与回退。
- 理论强度 — 适用模型、证明链接、时间与空间复杂度、能保证和不能保证的目标，注明形式化范围。
- 实验 — 数据与版本、划分/种子、样本数、基线、指标单位、总量和胜平负、规划开销、负例与尾延迟。
- 核验 — 原始结果和复现命令，说明是独立最优核对、执行消融、探索回放、正式留出或实机，列明未测项。
- 版本关系 — 是否改变旧入口、替代范围、历史结果链接和当前推荐用途。
```

1. 新内置方法按 [lab](experiments/lab/README.md) 的注册与依赖机制接入。可独立使用的插件优先放在 [planners](experiments/lab/planners)，实现 `decide(jobs, capacity, delta)`，声明影响结果的 `DEPENDENCIES`。离线工具给实际导入路径，勿伪装成已注册方法。
2. 表格第一列单独写反引号包围的准确名称，另列别名。能在 fresh900 比较的有序方法末列写「命中数 / 累计代价」，使用不带千分位的整数。执行策略另列闭环数据。新增方法暂未验证或不适用该口径时，末列单独写 `未测` 或 `不适用` 并在其他栏解释原因，复算会列为跳过。
3. 从仓库根目录执行下面的只读检查。第一条核对内置名、`lab/planners` 和 `time-domain/certified` 中直接定义 `decide` 的插件及本地链接，第二条按已核验的 fresh900 重新求有序代价，第三条验证移位和全局求解逻辑。若新增算法使用不同目录、接口或评价目标，同步扩展检查覆盖。文本覆盖检查无法判断证明是否成立或实验能否泛化。

```powershell
python -B experiments/check_algorithm_index.py
python -B experiments/check_algorithm_index.py --fresh
python -B -m unittest discover -s experiments/time-domain/certified -v
```

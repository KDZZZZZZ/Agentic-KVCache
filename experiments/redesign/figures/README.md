# 实验图与复现

**[修订版与 MDD 的两页对照图册](mdd/mdd_results.pdf)** 涵盖 CPU 主表的 122 个可执行条件、统一规则的消融和首轮两项 P3 实测。[图表数据、版本说明与复现命令](mdd/README.md)列出了四张图的来源。下方原有 P1/P2 图保留首轮数据和读速切片。

从仓库根目录运行以下命令。脚本使用 Python 标准库和 Matplotlib，本次渲染版本为 Matplotlib 3.10.6。每张图有可缩放的 PDF 和 300 dpi PNG，脚本均支持通过 `--output` 指定输出目录。[论文图注与 LaTeX 插图代码](latex_includes.tex)

```powershell
python -B experiments/redesign/figures/plot_scaling.py
python -B experiments/redesign/figures/plot_fixed_order.py
python -B experiments/redesign/figures/plot_paired_wait.py
python -B experiments/redesign/figures/plot_sensitivity.py
```

## T2　候选求值与完整规划

左图中两种方法沿同一恢复顺序，对每个前缀的全部候选精确计算 $F$ 和 $T$。逐个重新求解的整条路径预算止于 128 请求。右图比较完整的旧规划器和最终规划器，包含选序、后缀评分、零等待判定和最终驻留方案。两图都使用每请求 64 页且触发正等待分支的输入。曲线是三个输入种子的中位数，色带覆盖三个种子的最小值和最大值。每个种子先预热，$N\le128$ 时取三次运行的中位数，更大规模每个种子测一次。[PDF](t2_scaling.pdf) · [PNG](t2_scaling.png) · [绘图入口](plot_scaling.py) · [原始计时](../theory/results/t2_scaling.jsonl)

固定顺序图的左侧使用 3、5、8 请求的可穷举小例，比较逐保留向量、逐保留总量和端点法。右侧固定 32 个请求，将每请求页数从 16 扫到 4,096。每个计时点所比较的方法都返回相同的最小总等待。32 个请求下，保留向量数超过本实验的 40,000 个预算，右侧两条曲线采用实际完成的总量法和端点法。[PDF](t2_fixed_order.pdf) · [PNG](t2_fixed_order.png) · [绘图入口](plot_fixed_order.py)

## P1/P2　配对等待

每个点比较同一来源、会话包、并发、容量和读速下的累计等待 $J$。左列以秒报告三种方案的总量，中列显示 $\sum(J_\mathrm{control}-J_\mathrm{ours})$。右列分别统计本文方法等待更低、等待更高、相同正等待、双方均零等待的格数。容量是同并发校准工作集的倍数。图中仅包含每个数据源的中心读速，完整带宽切片见 CPU 原始表。[PDF](p1_p2_capacity.pdf) · [PNG](p1_p2_capacity.png) · [逐来源与容量的微秒原数](p1_p2_capacity.csv) · [绘图入口](plot_paired_wait.py)

每套数据使用两个留出包。LMCache 两包各 36 个会话，图中覆盖 $N=8,16,32$，共 30 个可执行条件。FreeInference 与 TraceLab 各包 64 个会话，覆盖 $N=8,16,32,64$，各有 40 个条件。不同并发取同一包的前 $N$ 个会话，同一包跨容量重复使用，因此这里的 110 个中心读速条件存在相关性。相同页速下分别汇总各数据源。FreeInference 的 16-token 块和另外两个来源的 64-token 页使用各自的传输成本。[CPU 结果定义与适配说明](../cpu/README.md) · [LMCache](../cpu/results/lmcache/paired.csv) · [FreeInference](../cpu/results/freeinference/paired.csv) · [TraceLab](../cpu/results/tracelab/paired.csv)

绘图程序发现已完成的三个目标数据源后，核对每个执行格的容量、基线读速、本文方法等待及两个对照。然后用清单与跳过记录核对完整容量扫描。图中小数按显示精度取整，差值与胜负始终使用原始整数微秒计算。所有格均被跳过的行显示破折号。

敏感性图采用两组固定资源切片。并发图固定容量 0.5 倍、中心读速，分别取各个并发。带宽图固定 16 请求和中心容量，将读速缩放为 0.5、1 和 2 倍。每个数值都是两个留出包的配对等待差之和。FreeInference 在 16 请求、紧容量下，本文方法比主 MDD 多等 29.014 秒，比 Marginal 多等 92.694 秒。LMCache 和 TraceLab 在带宽切片上与两种对照的总等待均相等。随图 CSV 保留了双方均零等待、相同正等待和非平局的包数。[PDF](p1_p2_sensitivity.pdf) · [PNG](p1_p2_sensitivity.png) · [逐切片原数](p1_p2_sensitivity.csv) · [绘图入口](plot_sensitivity.py)

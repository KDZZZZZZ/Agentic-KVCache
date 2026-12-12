# M1　生产会话并发与私有前缀需求

[查看图 M1](results/m1.png) · [矢量 PDF](results/m1.pdf) · [中文论文](../../../paper/kv-latency-hiding.zh-CN.md) · [修订建议 R01](../../../paper/修订建议.md#r01)

M1 分开回答两个问题。GitHub Copilot 提供同一时间轴上的调用记录，可以测量会话重叠。LMCache、FreeInference 和 TraceLab 提供不同会话的前缀需求，用来构造指定规模下的需求分布。两部分没有把不同来源的会话拼成同一批生产请求。

## A、B　公开样本里的时间重叠

数据来自 Microsoft Azure Public Dataset 的 [GitHub Copilot Coding Agent Traces 2026](https://github.com/Azure/AzurePublicDataset/blob/master/GitHubCopilotCodingAgentDataset2026.md)，由 Banruo Liu、Haoran Qiu、Íñigo Goiri、Rodrigo Fonseca、Ricardo Bianchini、Esha Choukse 发布，见 [Agentic Coding in the Wild](https://arxiv.org/abs/2608.00101)。按 [CC BY 许可](https://github.com/Azure/AzurePublicDataset/blob/master/LICENSE) 使用。此处的会话归并、区间差集、敏感性分析、数值和图形均由本项目从[原始分片](https://github.com/Azure/AzurePublicDataset/releases/tag/ghcp-coding-agent-2026)重新计算。

- 七个文件合计 3,218,886,136 字节。按发布页 SHA-256 校验，摘要固定在 [fetch.py](fetch.py)。仅缓存原始数据和中间区间到当前用户主目录下的 `.cache/kv-agent-m1/ghcp-coding-agent-2026`。本目录只保存聚合结果。
- 与[官方加载器](https://github.com/Azure/AzurePublicDataset/blob/master/analysis/GitHubCopilotCodingAgents/trace_loader.py)一致，将 `timestamp` 解释为开始，按 `duration_ms` 生成结束时刻，只计含实际函数调用的工具批次，排除 82,630 个空批次。用[数据卡](https://github.com/Azure/AzurePublicDataset/blob/master/analysis/GitHubCopilotCodingAgents/DATASET_CARD.md)核对 301,026 条会话记录、1,189,581 轮、9,310,255 次模型调用、7,767,261 个工具批次和 8,681,190 次工具调用。
- 其中 23 次模型调用、2 个工具批次缺少有效的时间或时长，不能构造区间。1 条会话记录无有效事件。剩余 301,025 条记录的会话标识互异。12,947 个工具批次的计量时长为零，不增加并发。详见[事件计数](results/copilot_counts.csv)。
- 采用 UTC 时间，精度为微秒。窗口从 2026 年 6 月 1 日 00:00 到 6 月 8 日 00:00，左闭右开。对跨界区间只计算窗内部分。每个会话从最早的有效模型或工具事件开始到最后一个有效事件结束，包含空闲。该定义与 M365 论文仅用首末模型调用的定义略有差异，两个峰值不做横向比率比较。
- 将同一会话中重叠或首尾相接的工具批次合并。任意时刻，工具并发是至少有一个工具批次执行中的不同会话数。另作两组对照，第一组从工具区间并集中扣除同一会话有模型调用的时段，第二组仅保留原长不超过 60 秒的连续工具区间。两项分别计算。第二组先按合并后、窗口裁切前的完整长度筛选，超过阈值的整段移除。
- 按事件时刻排序，同刻变化一起生效。CDF 的权重是状态持续时间，总分母为 604,800 秒，含零并发。分位数取累计时长达到相应比例时的最小并发值。按时间积分得到的会话总时长须与区间长度之和一致。图中五分钟均值仅用于显示时间变化。[时间序列](results/copilot_5min.csv) · [完整 CDF](results/copilot_cdf.csv) · [峰值和分位数](results/copilot_summary.csv)

| 同时满足条件的会话 | 中位数 | P95 | 峰值 | 至少 128 的时间比例 |
|---|---:|---:|---:|---:|
| 存续 | 1,615 | 4,427 | 4,915 | 99.97% |
| 执行工具 | 174 | 321 | 393 | 64.68% |
| 执行工具且同会话未记录模型调用 | 157 | 280 | 337 | 60.62% |
| 仅保留不超过 60 秒的工具区间 | 17 | 47 | 80 | 0% |

共有 6,625,667 段与窗口相交的正时长工具区间，其中 107,983 段超过 60 秒，合计贡献 88.23% 的工具会话时间。时间占比受长区间影响很大，不能从批次数直接推断。长区间可能包含等待或其他停顿，数据未提供该期间 KV 驻留或持续占用计算资源的证据。

这些是非企业用户公开样本内的观测。没有用未知抽样率反推平台总量，也没有资源池、实际页驻留、调度器队列或请求已具备恢复资格的标志。M1 无法直接给出生产单池规划规模。T2 的 128 和 1,024 为构造的规划器压力输入，详见[理论核验与扩展性](../theory/README.md)。

## C　按轮次对齐的需求分布

[来源与口径](results/local_sources.csv) · [分组统计](results/local_profiles.csv)

读取原有冻结的 test1 和 test2，排除 cal，校验摘要和会话互斥。LMCache 有 72 个会话，另两源各有 128 个，均保留 6 次转换。各来源的间隔分别来自前后请求间隔、工具触发后的请求间隔、工具发出至结果的耗时，均按原实验筛选在 60 秒内。这些间隔与图 B 中的连续工具批次区间不能直接等同。

按会话标识的 SHA-256 排序，在每个轮次用长度为 $N$ 的环形窗口选出不同会话。同一会话在每轮中出现次数相同，若 $N$ 等于会话总数则整轮只取一次。每组相加完整私有前缀页数乘每页 token 数。LMCache 和 TraceLab 为 64，FreeInference 为 16。相邻窗口重叠，分位数描述这批组合的分布。图 C 的两轴取对数，阴影是中位数到第 95 百分位的范围。每组 128 时只有后两源支持，且各仅 6 个轮次，未外推到更大的池。

## 复现

在项目根目录用现有 Python 3.12 环境执行。需要 requests、NumPy 和 Matplotlib，本机可用 orjson 加速 JSON 解析，缺少时自动使用标准库。绘图采用微软雅黑。只重绘时运行最后一条即可。

```powershell
python -B experiments/redesign/m1/fetch.py
python -B experiments/redesign/m1/extract.py --workers 4
python -B experiments/redesign/m1/sweep.py
python -B experiments/redesign/m1/local_sources.py
python -B -m unittest discover -s experiments/redesign/m1 -p "test_m1.py"
python -B experiments/redesign/m1/plot_m1.py
```

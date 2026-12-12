# 新算法低成本初筛

[算法总览](../../../ALGORITHMS.md) · [入口](../quick_eval.py) · [静态核验](../screen_static.py) · [校准对照](../selection/calibration.csv) · [正式 P1](../RESULTS.md)

**先比较同一批校准会话的六轮累计等待，再看静态解和规划成本。** 初筛与 P1 共用 CPU 执行器和三个数据来源，只取 `cal`。正式 P1a–P1d 统一用[冻结的 test1–test3](../datasets/holdout.md)，两组会话不重叠。主算法沿用[原选型锁](../selection/lock.json)。没有单次等待排名。

## 2026-12-12 首批结果

表中每个方法跑 18 个条件。相对降幅为 `100 × (1 − 候选累计等待 / 对照累计等待)`，正数表示少等。胜平负按整包累计等待逐条件比较。校准包会复用，18 个条件不能当作 18 个独立样本。

| 方法与汇总 | 静态命中 / 900 | 累计有序代价 F | 128 请求中位数 | 六轮累计等待 J（秒） | 对 Ours 降幅 | 对 Ours 胜 / 平 / 负 | 对 MDD-Base 降幅 | 对 MDD-Base 胜 / 平 / 负 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [Ours](../selection/lock.json) | 694 | 152270 | 49.33 ms¹ | 3328.887 | — | — | 14.34% | 13 / 5 / 0 |
| [Relocate-1](1d7f04e4caee3ca4/summary.csv) | 750 | 150317 | 96.85 ms | 3355.280 | −0.79% | 3 / 13 / 2 | 13.66% | 12 / 5 / 1 |
| [Chain-Read](9d1e9e5476c4f0c8/summary.csv) | 805 | 149285 | 121.83 ms | 3368.559 | −1.19% | 3 / 13 / 2 | 13.32% | 12 / 5 / 1 |
| [Read-Guard](9e829029373d8e80/summary.csv) | 780 | 150498 | 106.54 ms | 3373.006 | −1.33% | 3 / 13 / 2 | 13.20% | 12 / 5 / 1 |
| [Area-Guard](718d951a0d6e5a5e/summary.csv) | 733 | 151552 | 104.02 ms | 3351.204 | −0.67% | 2 / 15 / 1 | 13.76% | 13 / 5 / 0 |
| [Read-only](2f93d46df86b2110/summary.csv) | 707 | 151961 | 31.53 ms | 3368.232 | −1.18% | 2 / 15 / 1 | 13.32% | 13 / 5 / 0 |
| [First-Read](608adb55be0fb69a/summary.csv) | 694 | 152270 | 46.17 ms | 3328.771 | +0.0035% | 3 / 15 / 0 | 14.34% | 13 / 5 / 0 |
| [Lazy-Prefix](4cfdb6576bd60c95/summary.csv) | 694 | 152270 | 19.63 ms | 3328.887 | 0.0000% | 0 / 18 / 0 | 14.34% | 13 / 5 / 0 |
| [Keep-Due](75f26eff2cb8dba9/summary.csv) | 718 | 151805 | 21.03 ms | 3327.800 | +0.0327% | 3 / 15 / 0 | 14.36% | 13 / 5 / 0 |
| [Head-Read](c99a07c06bd2b2c8/summary.csv) | 715 | 151925 | 30.83 ms | 3328.497 | +0.0117% | 3 / 15 / 0 | 14.35% | 13 / 5 / 0 |
| [Pair-Read](999bf7b1ff2750cc/summary.csv) | 716 | 151960 | 21.80 ms | 3328.713 | +0.0052% | 4 / 14 / 0 | 14.34% | 13 / 5 / 0 |
| [Cut-Online](b9331a77034147ca/summary.csv) | 735 | 151509 | 22.29 ms | 3327.607 | +0.0385% | 3 / 15 / 0 | 14.37% | 13 / 5 / 0 |
| [Endpoint-Front](e981e534f61644ad/summary.csv) | 694 | 152162 | 21.91 ms | 3328.795 | +0.0028% | 3 / 15 / 0 | 14.34% | 13 / 5 / 0 |
| [Endpoint-Path](716014617698acba/summary.csv) | 740 | 149938 | 69.77 ms | 3329.331 | −0.0133% | 0 / 17 / 1 | 14.33% | 13 / 5 / 0 |
| [Rank-Path](d5ce16502ea17195/summary.csv) | 740 | 149938 | 58.27 ms | 3329.331 | −0.0133% | 0 / 17 / 1 | 14.33% | 13 / 5 / 0 |

¹ Ours 的时间来自[已锁定的历史测量](../selection/timing.csv)。同一 Copilot 输入，单进程先热身一次再取三次中位数。新候选分别运行，机器有其他负载，不宜据此精确比较倍数。所有候选在该 128 请求快照的 F 均为 8,652,466,199 微秒，和 Ours 相同。100 ms 是本轮离线选型的参考预算。模拟等待不含规划墙钟。MDD-Base 的 18 条校准记录合计 3,886.001 秒。

**目前保留 Ours。** First-Read 仅节省 0.116296 秒，约占总等待的 0.0035%。Chain-Read 静态多命中 111 例，但六轮多等 39.672 秒。Area-Guard 对 MDD-Base 没有败例，对 Ours 仍有一个明显退化点。相同快照上的改善不能约束更新后的驻留状态和重排时机。这里尚未定位导致退化的具体动作。

### 负例定位

Lazy-Prefix、Keep-Due、Head-Read、Pair-Read 和 Cut-Online 在这批校准条件下均未落后。Cut-Online 的累计降幅最大，较 Ours 只少等 1.280296 秒。Lazy-Prefix 的 18 个等待总量逐项相同。Endpoint-Path 有一项多等 0.444104 秒。规划计时来自各自运行，仅用于初筛。

下表给出候选相对 Ours 多等的秒数，负数为节省。表中候选的退化都在 FreeInferenceXL 的 32 会话组。后续的 Endpoint-Path、Rank-Path 在 Copilot 32 会话、0.75 倍容量各退化 0.444104 秒。后续检查相同条件时保留其他来源和全部资源点。

| 方法与逐条件数据 | 0.5 倍容量 | 0.75 倍容量 | Copilot 六条件合计 | TraceLabXL 六条件合计 |
|---|---:|---:|---:|---:|
| [Relocate-1](1d7f04e4caee3ca4/closed.csv) | +23.0925 | +3.9450 | −0.609608 | −0.035184 |
| [Chain-Read](9d1e9e5476c4f0c8/closed.csv) | +36.5370 | +3.7800 | −0.609608 | −0.035184 |
| [Read-Guard](9e829029373d8e80/closed.csv) | +40.8595 | +3.9045 | −0.609608 | −0.035184 |
| [Area-Guard](718d951a0d6e5a5e/closed.csv) | +22.4215 | −0.0955 | −0.008796 | 0 |
| [Read-only](2f93d46df86b2110/closed.csv) | +39.5685 | −0.2145 | −0.008796 | 0 |
| [First-Read](608adb55be0fb69a/closed.csv) | −0.0090 | −0.0985 | −0.008796 | 0 |

## 复测和新增方法

修复 Windows 子进程中旧脚本的导入顺序后，五种方法的逐例有序代价、逐条件六轮结果和汇总文件均与首轮逐字节一致。上表采用复测中位数。首轮计时保存在 [Relocate-1](b5bb643d82a1c725/timing.csv)、[Chain-Read](fe570aa181f2d4f3/timing.csv)、[Read-Guard](8c619ea35e01b2b5/timing.csv)、[Area-Guard](4c346d605aa7b0fb/timing.csv)、[Read-only](b454c50de2da5563/timing.csv)。例如 Relocate-1 两次中位数为 157.04 和 96.85 ms，单个快照计时不足以判断是否稳定满足预算。

从仓库根目录执行。第一条列出已登记且可用的选序方法，第二条只查缓存，第三条只补缺少的版本。

```powershell
python -B experiments/lab/quick_eval.py
python -B experiments/lab/quick_eval.py Relocate-1 Chain-Read Read-Guard Area-Guard Read-only First-Read --dry-run
python -B experiments/lab/quick_eval.py Relocate-1 Chain-Read Read-Guard Area-Guard Read-only First-Read
python -B experiments/lab/quick_eval.py Lazy-Prefix Keep-Due Head-Read Pair-Read Cut-Online Endpoint-Front Endpoint-Path Rank-Path
```

1. 在 [ALGORITHMS.md](../../../ALGORITHMS.md#maintain) 登记方法名、适用目标和实现。自定义选序器放在 [planners](../planners)，按[插件接口](../README.md)声明依赖。离线证明器、不同目标或特殊执行动作需各自的小型协议。仅有描述的构造先标未测。
2. [fresh900](../validation/summary.csv) 逐例重新计算返回顺序的精确驻留代价，核对最优值、驻留和启动延迟。此处评估给定顺序，实际动作在闭环另测。单独记录 Copilot 校准包 128 请求、第六轮、0.5 倍容量的规划时间。
3. 保持原[校准协议](../selection/protocol.json)，Copilot、FreeInferenceXL、TraceLabXL 各取 12 和 32 会话，容量为 0.5、0.75、1 倍，原速，每批 16 页，每会话六轮。只跑新方法，核验并复用 Ours、MDD-Base 共 36 条对照。除总量外，清单中的 `macro_ratio` 为各来源相对 MDD-Base 的比值等权平均。
4. 每个新候选默认最多 90 秒，超时标记未完成，不计分。每项完整结果包含 `fresh.csv`、`timing.csv`、`closed.csv`、`summary.csv` 和 `manifest.json`。方法源码、声明依赖、输入、协议或公共执行器变化时生成新的目录。重新运行会核验文件哈希，修改索引说明不会触发重算。
5. 把结果、负例与原始链接写回算法条目。初筛不自动触发完整 P1、P2 或 GPU 实验。进入正式对比时再固定候选和对应消融，避免用留出测试包反复调参。

# KV 缓存调度的 Lean 形式化

对应[中文主稿](../paper/kv-latency-hiding.zh-CN.md)第 3–5 节。页数使用自然数，工具返回、每页读时长、恢复和释放使用实数。每个请求的释放事件按其页数计重。请求在 Lean 中从 0 编号，前缀长度为 0 时用时刻 0。模型也允许空快照和零页请求，因此覆盖主稿要求的非空、正页数实例。

## 已核验的结论

| 主稿位置 | Lean 声明 | 证明内容 |
| --- | --- | --- |
| 定理 1、式（2） | [singleCutoff_reassign](KVCache/Retention.lean#L243) | 从任意可行的逐页分配出发，复用原读取区间和恢复时刻，构造按恢复顺序读取的方案。前缀保留量同时达到上界，至多一个请求部分保留。 |
| 式（4）、引理 1 | [capacityFits_iff_capacityTime_le](KVCache/Capacity.lean)、[recoveryTime_le_of_prefixFeasible](KVCache/Endpoints.lean) | 将重复释放事件上的容量条件连接到串行读页和固定保留量下的最早恢复递推。不可用的累计槽位序号由可行性谓词判定。 |
| 引理 2、式（7） | [prefixFeasible_optimistic_iff](KVCache/Endpoints.lean) | 乐观恢复向量可达当且仅当 $L\le K\le U$。 |
| 引理 3、式（8） | [adjacent 和 adjacent_aligned](KVCache/FixedOrder.lean) | 对实际构造出的乐观恢复向量证明 $L\le U+1$，工具返回和持页时长均对齐页时钟时证明 $L\le U$。 |
| 定理 2、式（9） | [endpoint_attains_physical_minimum](KVCache/TimelineBridge.lean) | 端点集合中的一个保留量实现固定顺序下所有逐页调度中的最小总等待。两个可行端点代价相同则取较大值。 |
| 逐页调度与前缀约束 | [prefixFeasible_iff_physicalPlan](KVCache/TimelineBridge.lean) | 证明两种定义容许相同的恢复向量。构造同一份串行读表满足各前缀的恢复时刻，核验每页完成时刻和全时域占槽约束。反向从任意逐页读表推出前缀约束。 |
| 推论 1 | [zeroWait_physical_iff 和 zeroWait_readyOrder_iff](KVCache/ZeroWait.lean) | 检查固定顺序下逐页调度零等待的充要条件，并证明零等待计划兼容任意按返回时刻非递减排列的顺序。 |
| 定理 3、式（12）–（14） | [candidate_prefix_agrees 和 candidate_dominance](KVCache/PrefixCandidates.lean) | 共同前缀的容量上端点独立于追加请求。区间交错时两个共享端点足以分别比较末项恢复时刻和总等待。 |

后续形式化范围包括式（A1）的误差界、式（15）的记录复用、候选扫描的复杂度、自由选序的 NP 难性、后缀下界和完整启发式。推论 1 的排列结论与具体快照重编号之间也还有一层衔接。

## ARIS 复核

同族 Codex 子评审独立回译了快照与端点的定义，检查了同刻释放和零持页时长，并复核了逐页调度与前缀约束的双向连接。复核指出式（9）的平局规则应体现在导出的定理类型中，现已将它加入两个最优性定理。跨模型家族的复核待补。

## 复现

Lean 固定为 [4.36.0](https://github.com/leanprover/lean4/releases/tag/v4.36.0)，Mathlib 固定为 `lake-manifest.json` 中的 `fc4f59e577feb1a4956671bc04ac18aaaf8cd842`。

```sh
cd lean
lake exe cache get
lake build KVCache
lake env lean Audit.lean
```

`Audit.lean` 独立导入构建产物，打印模型定义、主定理类型和传递公理。正式核验的原始输出见 [verification.txt](verification.txt)。

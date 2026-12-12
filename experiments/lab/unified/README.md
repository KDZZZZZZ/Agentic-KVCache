# 统一 KV 调度执行层 v1

[算法索引](../../../ALGORITHMS.md) · [逐组结果](results/summary.csv) · [运行指纹](results/manifest.json) · [HiCache 实测](results/host.json) · [Rust 计时](results/bench.json)

**在本次 Copilot 单波回放中，Ours 相对 MDD 的优势从 P1 的 9.50% 缩小到约束 CPU 就绪等待的 0.48%。累计准入等待反而增加了 0.21%。** 三包九个条件中，按准入时间比较，Ours 仅 1 胜、4 平、4 负。实测文件和主存路径已通过内容核对。当前机器没有 CUDA GPU，尚无新版 P3 推理结果。

## 证据范围

| 层次 | 执行内容 | 能说明什么 |
|---|---|---|
| 配对 P1 | 冻结的 paired soft 模拟器，单轮相同输入和有效开局前缀 | 不含 GPU 及额外释放延迟的 J |
| 约束 CPU | 45 波，3 包 × 3 规模 × 5 策略。逻辑时钟包含一条非抢占读通道、GPU 重复副本、锁、预留和延迟回收 | 30,977 个决策全部通过纯 Python 重算。模拟等待不含求解墙钟 |
| 主存与文件 | test1 上 15 波，固定版 UnifiedRadixCache、MHATokenToKVPoolHost、HiCacheFile、单线程真实读和前缀发布 | 11,090 页调度读取，含预热在内共核对 21,590 页内容，1,728 个计划复核通过。各波结束实际主存槽位全部归还 |
| 单卡 P3 | 已接入调度器、真实申请及发布、合法驱逐堆、批准入和释放回调 | 135 次轮换已配置，预检因无可见 GPU 停止。未测试 CUDA DMA、模型输出和并发服务器性能 |

分支从 `eacfc52` 起步。旧 [P3b](../p3b_scale/README.md) 的历史数据和补丁不参与新执行。依赖锁见 [lock.json](protocols/lock.json)。硬件为 Linux x86-64，EPYC 7763，容器限额 4 核、16 GiB，Python 3.12.14，rustc 1.89.0，主存集成用 PyTorch 2.9.1+cpu。

## 实验输入与计时

从冻结的 [Copilot 留出数据](../datasets/holdout.md) 的 test1、test2、test3 各取前 64、128、256 个会话。三个包相互独立，同一包不同规模取嵌套前缀，所以每策略的 1,344 次恢复不能当成 1,344 个独立会话。只取第一段原始工具间隔，沿用旧 P3b 的尺度变换。页数取 `min(16, max(4, round(n_pages / 64)))`，每页 64 token。原始文本不可见，按 session_id 生成确定性私有 token，预热尾部是 8 个 80，恢复尾部是 8 个 81。GPU 客户端分别请求 1 和 8 个输出 token。

CPU 以总页数的四分之一、二分之一作为 GPU、主存容量，逆序填充模拟顺序预热后的热页。两层同时有前缀时，占用分别计费，可用长度取较长者。按 [标定配置](../../redesign/gpu/target_gpu.json) 每页 8,796 微秒，批量上限 16 页。4 至 16 页都落在第一个服务桶。CPU 将标定的 13,455,148 微秒当成占用期，主存和 GPU 同时占用，另设 **一页时间** 的释放滞后，可用 `--release-us` 修改。这里的滞后是建模假设。GPU 装入在 CPU 中瞬时完成，准入按已就绪请求的返回先后和可用 GPU 容量决定。P1 采用同一占用期，未加入额外滞后。CPU 执行是确定性的，每个条件只计一次。

主存检查使用真实文件和未锁页的 CPU 张量，页形状为 K/V × 28 层 × 64 token × 2 头 × 128 维 BF16，共 1,835,008 字节。每页填入独立 16 位编号并逐元素检查。设备分配器只提供空的 L1 描述，恢复和释放由测试驱动确认，读完成后推进逻辑时钟。文件可能命中操作系统页缓存。该检查不产生磁盘吞吐、GPU 等待或推理排名。

## 结果

每列均为三个包、三个规模合计，时间为累计秒，越低越好。主指标从应返回时刻起算。就绪是首次观测到完整可用前缀，准入是前缀可用且实际被接纳。CSV 另报最后一次连续就绪时间。P3 的准入点是 SGLang 加入 `can_run_list`，KV 就绪指 GPU 或可直接供加载的主存已覆盖，不能解释成 GPU 拷贝完成或首 token 出现。

| 全部恢复 | P1 J | 约束就绪 | 约束准入 | 读页 | 重读 | 及时页 / 6266 | 读序偏差次数 | 规划秒 | 重规划 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Native | 7407.959 | 10175.289 | 20803.867 | 9344 | 0 | 0 | 59 | 0.59 | 5583 |
| TripleKV | 7357.494 | 10168.950 | 20865.166 | 9386 | 11 | 130 | 52 | 3.38 | 6904 |
| CacheWise | 7170.792 | 9987.526 | 20797.230 | 8611 | 0 | 0 | 48 | 2.43 | 6350 |
| MDD | 6273.686 | 7475.360 | **17562.861** | 8998 | 392 | 594 | 54 | 2.38 | 5780 |
| Ours | **5677.935** | **7439.519** | 17600.136 | 8930 | 313 | 602 | 12 | 9.07 | 6315 |

| 规模 | Ours 就绪 | MDD 就绪 | Ours 准入 | MDD 准入 |
|---|---:|---:|---:|---:|
| 64 | 1164.250 | 1164.532 | 2893.173 | 2893.173 |
| 128 | 2117.116 | 2139.906 | 5076.151 | 5051.970 |
| 256 | 4158.153 | 4170.922 | 9630.812 | 9617.718 |

开局同组按运行前 GPU 未完整命中的键固定，共 1,010 次恢复。同时另列其中 GPU 和主存均不能完整覆盖的 657 次。每个条件均校验五策略对应的开局逐键页数相同。

| 策略 | 开局同组 J | 开局同组就绪 | 开局同组准入 | 开局需存储就绪 | 开局需存储准入 |
|---|---:|---:|---:|---:|---:|
| Native | 6256.150 | 8248.842 | 16124.595 | 5624.804 | 11330.321 |
| TripleKV | 6204.251 | 8238.901 | 16160.054 | 5584.528 | 11296.289 |
| CacheWise | 5943.601 | 7988.952 | 16008.765 | 6047.453 | 11580.051 |
| MDD | 5227.537 | 6071.875 | 13710.592 | 4878.533 | 10267.989 |
| Ours | 4670.749 | 6036.925 | 13734.494 | 4824.531 | 10253.876 |

- Ours 的就绪至准入累计耗时比 MDD 多约 73.12 秒，超过就绪阶段省下的 35.84 秒。仅看开局需存储子集会得到相反的准入排名。还不能从本对照中单独归因到某项物理约束。
- 及时覆盖的分母是开局需从存储补齐的页，分子是其中截止返回时已经预读完成且仍保有的页。重读按同一波内相同会话与页偏移的重复读取计。预读在需求到达时原地升级，完成整段投机读后若再次失效，等需求到达再读。
- 驻留按每次决策的绝对主存前缀计页次。Ours 实际接受 1,742,865 / 1,949,851，约 89.38%，TripleKV 为 8,483 / 8,483。其余方法没有要求锁定，兑现率留空。有效锁丢失直接判错。CPU 各方法非计划驱逐均为零。原生压力造成的额外回收单独计入 P3。
- 偏差按有跳过候选的发读次数计，另存逐候选原因。CPU 偏差全部来自容量不足。Ours 有 12 次、跳过 259 个候选，MDD 有 54 次、跳过 1,046 个候选。任一无解释的跳过或悬空票据均拒绝计分。规划、重规划和跳过原因是波级统计，在三个 cohort 行重复，汇总时只取 all。

## 实现与边界

- [策略](policies/registry.py) 共用 [状态](core/state.py) 和 [计划](core/plan.py)。Native 映射 P1 A 的按需 FCFS 与 LRU，TripleKV 复用 TripleKV-Oracle 的 FIFO、保护类和到期规则，CacheWise 复用门限和驱逐排序。它们是统一物理约束下的策略投影。Native 也走统一队列，不能代表未改动的原厂服务器。
- [P1 适配](policies/lab.py) 将 GPU 前缀从工作量中扣除，再把截点还原为主存绝对位置。MDD 调用 MDD-Base。Ours 首先检查按工具返回序的精确方案，零等待即结束，否则比较自由序与返回序的精确解，正代价平局取自由序。优化对象是给定顺序的驻留，不能保证自由序全局最优。共享执行器按逆读序给这两个方法提供候选优先级，保留差异来自计划。冻结 P1 的软执行回收和重规划规则仍由原模拟器负责。
- [执行器](executor/scheduler.py) 先观察，再发布已完成传输、处理返回和重规划。一个读票据只申请一次槽位。新计划不会重新申请已提交的传输，发布时再核对所属轮次、锚点和票据。容量不足时先结束旧计划，再对需求进度所需的冲突保留给出拒绝回执。原生锁和 DMA 始终优先。空闲项优先回收，等待项只从合法候选中按计划选择。
- [SGLang 适配](backends/sglang/runtime.patch) 仅接管指定恢复请求的预取和需求读、在原生合法堆上增加排序、记录真实批准入与释放。工作线程只做文件读与已分配页的填充，树分裂、发布、锁和回收都留在调度线程。仅支持单卡、单调度器、私有前缀、FULL MHA、write-through、file、page_first_direct 和 Python 树。计划使用观测时钟，实机事件另记墙钟和实际 GET 起止时间。
- 新策略通过 `--policies p1:/绝对路径/策略.py` 复用 lab 的 `decide(jobs, capacity, delta)`，也可用 `snapshot:/绝对路径/策略.py` 实现 `decide(snapshot)`。有状态插件额外提供 `create()` 返回带 `decide` 和 `observe(event)` 的新实例，确保复核隔离。插件应为可信本地代码。未定义 P1 对应关系时 J 留空。
- [Rust](policies/order.rs) 仅加速有界整数 MDD 选序与等服务时长的 Ours 选序。等时长时最早可用与最早释放的候选相同，省去后缀比较。两者选序均为 O(n²) 时间、O(n) 辅助空间。非等长 Ours 回退 Python。最终的固定序求解、零等待和返回序保底全部用原代码。Rust 不依赖第三方 crate，1,000 组随机输入 × 两方法与原始解逐项一致。
- 三个包的开局快照交替计时，预热后每版本每包 10 次，取 30 次决策的中位数，包含 Python 调用和最终驻留求解，不含编译、读写与推理。下表单位毫秒，单独计时与整波多进程的规划时间不能直接换算。

| 规模 | Ours Python | Ours Rust | MDD Python | MDD Rust |
|---|---:|---:|---:|---:|
| 64 | 4.069 | 0.526 | 0.599 | 0.134 |
| 128 | 12.900 | 1.036 | 2.043 | 0.277 |
| 256 | 54.043 | 2.350 | 8.991 | 0.684 |

## 复现

在仓库的 `experiments/lab` 下运行。CPU 只需 Python 3.11+，Rust 可选。运行器用源码、配置、输入、运行环境和 Rust 产物哈希标识每次尝试，逐文件核对已完成记录，再重新审计。原始日志放入独立目录，失败不参与统计。

```bash
python -B -m unittest discover -s unified/tests
python -B -m unified.run --backend cpu --rust on --workers 4 --output /tmp/kv-cpu
python -B -m unified.bench /tmp/kv-bench.json
python -B -m unified.run --backend sglang --dry-run --output /tmp/kv-p3
```

没有 rustc 时运行 CPU 可用 `--rust off`。下载包中的 `raw/cpu` 与 `raw/host` 可用下列命令复核，省略 `--full` 只核对指纹、文件和表格。重新跑分会生成新的计时与压缩文件哈希。

```bash
python -B -m unified.audit.verify /绝对路径/raw --full --workers 4
```

SGLang 的干净 Python 源码取自 [固定提交](https://github.com/zhhangBian/sglang-note/tree/762106ef6b19302d1a8f4ffc3321240e0ee5551c)。准备工具接受该提交的 codeload 归档或含原始 python 目录的工作区，拒绝已修改的源码。安装匹配的 SGLang 依赖、PyTorch、C++ 编译器、Ninja 和 OpenSSL 开发头，文件哈希扩展首次运行会在本地编译。适配工具只生成 Python 源码树，CUDA 运行仍需该版本的原生依赖。

```bash
python -B -m unified.backends.sglang.prepare /绝对路径/sglang-unified-pin.tar.gz /tmp/kv-runtime
export PYTHONPATH="$PWD:/tmp/kv-runtime/python:$PYTHONPATH"
export SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND=python
export OMP_NUM_THREADS=1
UNIFIED_TEST_SGLANG=1 python -B -m unittest discover -s unified/tests
python -B -m unified.backends.sglang.host_check --storage /tmp --output /tmp/kv-host
```

主存检查的输出应使用空目录。正式 P3 使用 Qwen/Qwen2.5-1.5B-Instruct 的本地快照，原协议修订为 `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`。选择一张可见 CUDA 卡，设置 `MODEL` 和 `STORAGE`。每波使用独立本地服务和文件目录，所有预热文件可用后才开放恢复，连接池上限为规模加 16。正式矩阵前两波即 Ours 与 MDD 的 64 会话试运行，校验通过才继续。使用 `--pilot` 可单独运行这两波。若实际开局覆盖或输出哈希不同，会保留日志并拒绝配对。重复数允许 3 至 5。

```bash
python -B -m unified.run --backend sglang --rust on --repeat 3 --runtime /tmp/kv-runtime \
  --model "$MODEL" --storage "$STORAGE" --output /tmp/kv-p3
```

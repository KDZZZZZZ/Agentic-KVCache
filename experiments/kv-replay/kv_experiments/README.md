# KV 分页调度实验复现

[实验报告](REPORT.md) 包含配对结果、反例与硬件限制。[PDF 版](REPORT.pdf) 可直接阅读或打印。[基线说明](PAPER_BASELINES.md) 给出论文规则、适配假设和来源。[原计划](KV_SGLang_experiment_plan.md) 与 [数学推导](kv_page_proof.md) 随包保留。

结果表中的 **E / Ours 是本文完整算法**。每次先按工具返回时间排序并精确求解。零等待时直接返回全局最优计划，有等待时才搜索候选恢复顺序，再精确求解驻留与读页计划。**D 是仅执行第一阶段的消融对照**。小实例的分支计数由 `verify_experiment.py` 核对，主实验中 E 的逐次规划由 `audit.py` 从冻结输入复跑。[求解器](page.py) · [分支计数](results/verification.json) · [主表复核](results/run_audit.json)

在解压后的 `kv_experiments` 目录执行以下命令。包中已含四个冻结的 token 回放包、MORI 消息包和本次所有结果文件。重跑会刷新相应 CSV；保留本次实测值时，请在解压副本中操作。`SHA256SUMS` 可用于核验交付内容。

## CPU 与冻结数据

默认 Python 3.12，本次实测 3.12.14。CPU 回放与小规模求解无需安装完整推理框架。Rust 仅用于原计划中的 C 对照。随包的 bridge 适用于 Linux x86-64，在其他平台可从未修改的上游 Rust 策略和适配器重建。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
rustc --edition=2021 -O legacy/bridge.rs -o legacy/bridge
python e1.py
python e1.py --timing
python benchmark.py old.json -o results/archive_rerun.json
python paper_experiments.py tiny
python paper_experiments.py classic
python e2.py
python paper_experiments.py matrix
python sensitivity.py
python external_validity.py
python paper_experiments.py secondary
python verify_experiment.py
python charts.py core
```

`e2.py` 和论文主矩阵默认从 `results/hicache_calibration.json` 读带宽。随包数值可复现本次 CPU 配置。要用新机器校准，先在该机按下一节运行 `native_disk.py`。独立 FreeInference 的已冻结会话、块数、时间戳差和划分在 `results/freeinference_sessions.csv`，可直接跑附加论文基线。

要从公开原始数据重建冻结包，可使用下列命令。第一步下载五个 parquet 分片及固定版本的 Qwen tokenizer，约 2.4 GB。MORI 消息构建会用同一模板逐轮核对 token ID。种子、分片和输出 SHA-256 见 [数据清单](frozen/manifest.json)。

```bash
python traces.py raw
python mori_replay.py freeze raw
python external_validity.py --free raw/free-week1.parquet
```

## 本地文件与有限 DRAM 的实测

以下命令检出实际 HiCacheFile 代码。本次 CPU-only 环境使用 Torch 2.9.1+cpu。GPU 的 SGLang 依赖使用单独环境。给工作目录留出约 4 GiB 以上空间，并预留 3 GiB 以上可用内存给回放器与框架开销。

```bash
RUN_DIR="$(pwd)"
git clone https://github.com/zhhangBian/sglang-note.git sglang-pinned
git -C sglang-pinned checkout 762106ef6b19302d1a8f4ffc3321240e0ee5551c
git -C sglang-pinned apply "$RUN_DIR/gpu/engine.patch"
python -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.9.1'
export PYTHONPATH="$RUN_DIR/sglang-pinned/python"
mkdir -p trial-storage
python native_disk.py --directory trial-storage
python verify_experiment.py --engine sglang-pinned
python disk.py --directory trial-storage
python paper_disk.py --directory trial-storage --out results/paper_disk_new.jsonl --repetitions 3
```

新日志单独命名可完整保留本次测量。若重建本地所有图表，请在空结果目录的副本中从头执行，并给 `paper_disk.py` 使用默认输出名 `results/paper_disk.jsonl`。该文件按包、压力、策略、重复编号追加，重启会接着未完成的项继续。首次运行先生成页文件并 fsync，每个条件发出文件级冷读提示。每次真实读都写入有限的物理缓冲并校验 SHA-256。内核实际读量来自 Linux `/proc/self/io`。原生读接口计时覆盖字节搬入 tensor，回放墙钟包含校验、事件调度和 OS 唤醒。共同的校准包仅跑一次，正式包每点默认三次。

```bash
python select_paper.py
python charts.py disk
python audit.py
python gpu_suite.py matrix
python gpu_suite.py matrix --design original
```

## RTX PRO 6000 上的 SGLang

本包没有 GPU 实际成绩。使用与上文相同的固定 SGLang 源码和补丁，在目标机单独安装本分支要求的 CUDA、SGLang 和匹配的 kernel 依赖，确认该环境的 `torch.cuda.is_available()` 为真。将回放目录作为当前目录。主模型为 Qwen2.5-1.5B-Instruct，单卡 TP=1、bfloat16、64-token 页、独立 cache salt、write_through、file backend。0.5B 模型用于联调。套件读取引擎返回的实际页字节、L1/L2 物理容量和驻留区间。

```bash
python -m pip install -e ./sglang-pinned/python
python -m pip install aiohttp psutil
python test_protocol.py
python test_gpu_metrics.py
python gpu_suite.py debug --output gpu-debug --storage-root trial-storage
python native_disk.py --directory trial-storage
python gpu_suite.py pilot --output gpu-runs --storage-root trial-storage
python gpu_analyze.py gpu-runs --out gpu-pilot-summary
python gpu_calibrate.py gpu-runs --storage results/hicache_calibration.json --out gpu-target.json
python gpu_suite.py formal --config gpu-target.json --output gpu-runs --storage-root trial-storage
python gpu_analyze.py gpu-runs --out gpu-formal-summary
```

`results/cpu_config.json` 给出启动用容量和时间估计。在目标 GPU 运行 pilot 前，若磁盘校准与本包不同，可先在副本中执行 `python e2.py` 更新启动配置。正式配置由校准包上 A 的请求行绑定和释放事件、目标存储校准共同生成。多次 extend 合并，回收后再次绑定按独立时段加总。它衡量请求的 KV 行占用；共享树物理页的最终释放仍受其他引用影响。校准输出会记录每个分桶的样本数。程序不会用模型等待量生成 TTFT。

主表采用 [7 次校准及 63 次正式运行的预定清单](gpu/paper_matrix.csv)。原计划 A–E 有 [5 次校准及 45 次正式运行](gpu/run_matrix.csv)，可传 `--design original`。每次启动新 Engine，使用新的 L3 目录并依固定顺序预热。默认保留引擎原生整段准入，可传 `--batch 16` 使用累计前缀分批请求，需为改动的条件指定独立输出目录。单个运行可用 `--run-id` 指定，重试记录保留在 `attempt-*`。单轮缓存操作的拒绝、超时或协议错误与模型请求完成数分列。

pilot 先查 A 的缺页路径、`observed_page_bytes`、`host_tokens`、设备命中、逻辑和内核读量，再核对有控制策略的提交及完成。如果 L1 容纳全部复用集，可在校准包上调整 `--l1-tokens` 并固定该值，用新目录重跑同组策略。宿主机页池可能向上对齐，应以实际容量核对同组。默认每次预热后只对本试验已有 L3 文件给出冷读提示，可用 `--cache-state as_written` 做单独敏感性实验。进程读字节涵盖还在运行的相同服务 PID，逻辑逐页读由引擎单独记录。共享树与 L1 全命中、分配拒绝、退回需求读均可从日志复核。端到端分配、显存适配及性能仍需在目标卡检验。

Engine PR #54180、Router PR #54181 和旧边际策略取自各自固定提交。主 GPU 回放器直接请求 Engine 的原生接口。可选 `gpu/router-exact-wait.patch` 适用于 Router 提交 `b884894f98de70022b28165832ea1fdb9cd64b1f`，有精确等待报告时旁路预测。旧策略提交为 `910b16f0152f5a7f74034f4add66998cb7f130d7`。工程来源与 SHA 见 [来源清单](PROVENANCE.json)。

## MORI 作者系统的单独回放

在另一环境检出作者同时提供的 Engine 和 ThunderAgent，以 Qwen 同版本、TP=1 与固定输出长度运行。MORI 使用作者的 write_back 和 LPM 设置。以下三个进程中，前两个保持运行，第三个从本实验目录启动。每个任务包写入独立日志，比较记录的真实 prompt/output 长度。该作者分支与主实验的缓存层次和写策略均有差异。

```bash
git clone https://github.com/cblmemo/mori.git mori-src
git -C mori-src checkout b4f6a1d50fe50a09b522f85333fa432871533690
python -m pip install -e ./mori-src/sglang/python -e ./mori-src/ThunderAgent
python -m sglang.launch_server --model-path Qwen/Qwen2.5-1.5B-Instruct --revision 989aa7980e4cf806f80c7fef2b1adb7bc71aa306 --port 30000 --tp-size 1 --dtype bfloat16 --enable-hierarchical-cache --hicache-write-policy write_back --hicache-ratio 1.0 --schedule-policy lpm --enable-metrics --enable-cache-report
```

```bash
thunderagent --backend-type sglang --backends http://127.0.0.1:30000 --port 8300 --metrics
```

```bash
python mori_replay.py run --bundle frozen/mori/test1.json.gz --log mori-test1.jsonl
```

同一套客户端也有完整的批次入口。原版两个组件安装后，运行 `python mori_suite.py --output mori-runs` 会为校准包和三个留出包分别启动新 Engine 和新 ThunderAgent，并汇总 TTFT、JCT、输出吞吐、长度不匹配和释放数。可用 `--host-ratio 2.0` 复测作者的第二档容量。各次运行保留原始日志。

CPU 可独立执行 `python test_mori.py mori-src/ThunderAgent`。本次使用的就是作者的 HTTP 调度服务，测试后端只验证流协议、长度和 release。[作者运行说明](https://github.com/cblmemo/mori/tree/b4f6a1d50fe50a09b522f85333fa432871533690)

## 数据与署名

冻结数据来自 sammshen 的 LMCache Agentic Traces 与 Harvard MADS 的 FreeInference。两份数据均按 CC BY 4.0 提供。本包的转换包括轨迹筛选、按会话拆分、Qwen 模板分词或块链提取以及时间单位换算。Qwen tokenizer 和模型使用 Apache-2.0。未重新分发 GPU 模型权重。随包 Rust 调度器沿用随附 Apache-2.0 许可证。论文原文和其他框架代码按链接及哈希固定。[LMCache 数据](https://huggingface.co/datasets/sammshen/lmcache-agentic-traces) · [FreeInference 数据](https://huggingface.co/datasets/harvardMadsys/freeinference_agentic_trace) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) · [Qwen 模型](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) · [Rust 许可证](legacy/LICENSE)

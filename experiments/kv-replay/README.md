# KV 页调度实验代码、执行器和结果

先打开 [实验报告 PDF](kv_experiments/REPORT.pdf) 或 [真实轨迹多指标工作簿](KV_trace_metrics.xlsx)。工作簿中的等待分布可以追溯到同包 CSV 的逐次恢复记录。

## 执行器的来源

| 组件 | 来源 | 本次如何使用 |
|---|---|---|
| 数学求解器 | 你提供的归档中的 `page.py`。实验版把正等待分支逐步选序的循环抽成生成器，便于分别计时并记录分支。 | E 调用完整的两阶段求解器，D 调用固定返回顺序的精确求解器。[最初的上传包](<original_inputs/kv_page_scheduler (1).zip>) · [逐行差异](provenance/uploaded_solver_to_experiment.patch) · [实际使用的求解器](kv_experiments/page.py) |
| CPU 事件回放器 | 为这组实验本地编写的 Python 实现。 | 所有策略在同一个单读通道和缓存页预算下运行。`decide` 产生选序、留页和读门限，`simulate` 执行预读、裁尾、恢复、释放和闭环重规划。没有文件驱动时，事件按虚拟时钟推进。[策略交接](kv_experiments/policies.py) · [事件循环](kv_experiments/simulator.py) |
| 实际文件与 DRAM 回放 | 本地编写的 `RealDriver` 调用 SGLang PR #54180 固定提交中的 `HiCacheFile`。 | 仍然使用本地事件循环，驱动器分配物理主存页槽，通过单个后台线程读取文件、逐页验证 SHA-256，并用单调时钟记录动作。文件数据按真实页尺寸生成，工具返回和占用时间来自回放设置。[驱动器](kv_experiments/paper_disk.py) · [实际调用的 SGLang 类](upstream/sglang/python/sglang/srt/mem_cache/hicache_storage.py) · [原始日志](kv_experiments/results/paper_disk.jsonl) |
| 论文对照 | 在共用执行器中实现的论文策略适配。另保存了旧 Rust 策略、调用桥以及 MORI 作者的 ThunderAgent 代码。 | [适配边界与论文](kv_experiments/PAPER_BASELINES.md) · [策略实现](kv_experiments/paper_policies.py) · [Rust 调度器](kv_experiments/legacy/scheduler.rs) · [ThunderAgent](upstream/mori/ThunderAgent) |
| GPU 系统接入 | SGLang 固定版本和配套本地控制、计量补丁。 | 附客户端、引擎补丁、测试和冻结运行清单。GPU 正式推理实测数为零。MORI 使用作者代理配协议测试后端，其结果用于验证接口。[GPU 状态](kv_experiments/results/gpu_status/summary.json) · [GPU 运行清单](kv_experiments/gpu/paper_matrix.csv) · [MORI 测试](kv_experiments/results/mori_protocol.json) |

SGLang Engine 固定在提交 `762106ef6b19302d1a8f4ffc3321240e0ee5551c`。随包的 `upstream/sglang/python` 是本次工作区使用的 Python 源码树，已包含实验补丁，可直接用于 CPU 文件后端。对照原版的补丁见 [engine.patch](kv_experiments/gpu/engine.patch)。工作区的七个补丁后源码哈希均与实验清单相符。[Engine PR](https://github.com/sgl-project/sglang/pull/54180) · [固定提交](https://github.com/zhhangBian/sglang-note/tree/762106ef6b19302d1a8f4ffc3321240e0ee5551c) · [版本和文件指纹](kv_experiments/PROVENANCE.json)

## 怎么找到数据和结果

| 路径 | 内容 |
|---|---|
| [kv_experiments](kv_experiments) | 原实验交付的全部文件，含主代码、冻结输入、配置、Rust 源码与 Linux 二进制、协议测试、GPU 接入、图、PDF 和运行说明。内部哈希清单仍可单独核验。 |
| [kv_experiments/results](kv_experiments/results) | 小实例穷举、LMCache 和 FreeInference 的 CPU 结果、HiCacheFile 和 POSIX 测量、逐事件日志、参数和粒度对照、资源边界及核验结果。 |
| [analysis/tables](analysis/tables) | 工作簿的全部源表。含 8,424 条主数据集逐次恢复、2,808 条第二数据集逐次恢复、1,600 条文件回放逐次恢复；另附后续讨论中使用的批量对照和 648 个单页快照的 D/E 配对。 |
| [analysis](analysis) | 从主实验归档重新回放、汇总指标、生成 XLSX 和排版 PDF 的脚本。该目录中的脚本从自身位置解析包路径。 |
| [original_inputs](original_inputs) | 当时上传的求解器 ZIP、实验计划、数学推导及两份补充文字。 |
| [upstream](upstream) | 实际使用的 SGLang Python 源码树、MORI ThunderAgent、留存的 Engine 和 Router 对照文件及许可证。完整版项目的提交链接见来源清单。 |
| [diagnostics](diagnostics) 和 [provenance](provenance) | 额外保存的初期 I/O 冒烟日志、依赖版本、上传求解器差异和早期补丁制作脚本。冒烟日志单列；正式 I/O 表中的 200 次运行来自 `results/paper_disk.jsonl`。最终引擎补丁以 `kv_experiments/gpu/engine.patch` 为准。 |

## 复核和重建

在解压后的本目录核对完整性。该清单覆盖整个归档内除清单自身外的每个文件。

```bash
sha256sum --quiet -c SHA256SUMS
```

以下命令在 Python 3.12 下重建指标表、求解器分支记录和 Excel 工作簿。重建会写入输出，保留原始实测归档时可在解压副本运行。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r kv_experiments/requirements.txt -r analysis/requirements.txt
python analysis/trace_metrics.py
python analysis/executor_comparisons.py
python analysis/trace_workbook.py
cd kv_experiments
python verify_experiment.py --engine ../upstream/sglang
```

复跑真实文件实验还需本机的 CPU 版 Torch 和 Linux 存储。以下命令从 `kv_experiments` 中执行，使用随包的 SGLang 文件后端，将新运行写到独立日志。原环境使用 Torch 2.9.1+cpu。

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.9.1'
export PYTHONPATH="$(cd ../upstream/sglang/python && pwd)"
mkdir -p trial-storage
python paper_disk.py --directory trial-storage --out results/paper_disk_new.jsonl --repetitions 3
```

两份数据集的冻结回放输入已经随包提供。原始公开 Parquet 分片、第三方运行时安装包和模型权重由各自发布方提供。从发布源重建冻结输入的命令见 [完整复现说明](kv_experiments/README.md)，固定版本及 SHA-256 见 [LMCache 清单](kv_experiments/frozen/manifest.json) 和 [FreeInference 清单](kv_experiments/results/freeinference_source.json)。重新排版 PDF 另外使用 Pandoc、WeasyPrint 70.0 及 Noto CJK 字体。[PDF 排版脚本](analysis/render_report.py) · [原环境 Python 版本清单](provenance/python-environment.txt)

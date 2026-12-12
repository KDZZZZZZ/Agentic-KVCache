# 本仓库的算法维护约定

[ALGORITHMS.md](ALGORITHMS.md) 是团队查找、比较和调用算法的共同入口。新增算法、插件、消融变体或改变已有方法结果的修订，都要在同一次工作中按[条目模板](ALGORITHMS.md#maintain)更新总览。新结果、证明或反例出现后，更新对应方法的证据与边界。

- 写清注册名、版本、父算法、推导、可运行入口、默认参数、时间和空间开销、保证对象及失败情形。
- 记录数据来源、协议、对照、样本数、单位、结果、负例、原始文件与复现命令。区分有序代价、即时恢复、闭环与实机。未测或待证就明确标注。
- 保留历史版本和旧结果链接，区别正式主方法与探索候选。新增条目时保留 README 的统一入口。
- 收到新算法先查 [ALGORITHMS.md](ALGORITHMS.md)，按[低成本初筛](experiments/lab/screen/README.md)运行 `python -B experiments/lab/quick_eval.py 注册名`。复用锁定对照，记录静态最优命中、六轮累计等待、规划耗时与退化条件。初筛不使用留出测试集、不启动 GPU、不自动重跑完整 P1–P3。其他目标或暂缺实现的条目注明适用协议与未测项。
- 交付前运行 `python -B experiments/check_algorithm_index.py` 和相关实现测试。变更可用 fresh900 复算的选序方法时，再运行 `python -B experiments/check_algorithm_index.py --fresh`。新入口、不同目标或其他协议按实际情况补充对应核验。

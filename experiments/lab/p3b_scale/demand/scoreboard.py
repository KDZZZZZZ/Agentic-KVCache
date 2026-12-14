"""Render one table group per audited engine design, with the matched P1 cohort."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "rust"
NAMES = {"A": "Native", "MDD-Base": "MDD", "TripleKV-Oracle": "TripleKV"}
ORDER = ["Ours", "MDD-Base", "CacheWise", "TripleKV-Oracle", "A"]
STAGES = ("no_submit", "submitted_not_issued", "issued_not_started", "started_incomplete",
          "transferred_unconfirmed", "confirmed")
HEADERS = ["未提交", "已提交未发读", "已发读未开始", "传输未完", "传完未确认", "主存已确认"]


def matched_progress(row, replay):
    stages = json.loads(row["cold_milestones"])
    ready = json.loads(replay["cpu_cold_ready_sessions"])
    if (len(stages) != int(row["initial_missing"]) or not set(stages.values()) <= set(STAGES)
            or len(set(ready)) != len(ready) or len(ready) != int(replay["cpu_cold_ready_by_due"])
            or not set(map(str, ready)) <= stages.keys()):
        raise ValueError("Inconsistent cold session membership")
    counts = Counter(stages[str(i)] for i in ready)
    return [str(len(ready)), *(str(counts[k]) for k in STAGES)]


def rows(name, folder=OUT):
    with (folder / f"demand_{name}.csv").open(encoding="utf8", newline="") as stream:
        yield from csv.DictReader(stream)


def number(row, key, factor=1, precision=2):
    return f"{float(row[key]) * factor:.{precision}f}" if row.get(key) else "—"


def render(folder=OUT):
    data = [r for r in rows("metrics", folder) if r["source"] == folder.name]
    if not data:
        raise ValueError("No matching audited source")
    valid = {(r["run_id"], r["ref_run_id"]): r for r in rows("metrics_pairs", folder) if r["eligible"] == "True"}
    parity = {r["run_id"]: r for r in rows("parity", folder) if r["scope"] == "visible"}
    sizes = "、".join(map(str, sorted({int(r["n"]) for r in data})))
    lines = [f"# {sizes} 会话的 KV 恢复调度", "",
             "[执行协议](../demand/README.md) · [同组重放](demand_parity.csv) · [预取进度](demand_coverage.csv)"
             " · [物理读](demand_reads.csv) · [执行审计](demand_summary.csv) · [诊断明细](demand_metrics.csv)", "",
             "每行是一波 Copilot 单轮回放。按设计指纹分组。正值表示 Ours 的同组累计时间更低。每个策略每组只有一波。", "",
             "同组取开局未全部驻留 GPU 的会话。P1 的 J 是固定开局可见容量下，从工具返回到可恢复的累计等待。"
             "实机记录从返回到首次准入前最后一次确认存储就绪的累计时间，包含排队和轮询。两者分别比较，不能相减归因。", "",
             "门控阻塞只累计引擎已观察到存储未就绪至再次就绪的区间。它可能漏掉第一次检查前的等待，"
             "也包含轮询间隔。各列有重叠，不相加。", ""]
    groups = sorted((int(r["n"]), r.get("retired_guard", ""), r.get("refill", ""),
                     bool(r.get("registry_ack_count")), r.get("owner_progress") == "True", r["design_key"])
                    for r in data if r["policy"] == "Ours")
    if len(groups) != len({r["design_key"] for r in data}):
        raise ValueError("Expected one Ours wave per design")
    for _, _, _, pipelined, progress, key in groups:
        group = sorted((r for r in data if r["design_key"] == key), key=lambda r: ORDER.index(r["policy"]))
        ours = group[0]
        if ours["policy"] != "Ours" or any((ours["run_id"], r["run_id"]) not in valid for r in group[1:]):
            raise ValueError("Missing validated pair")
        label = "合并候选" if ours["global_mode"] == "True" else "动态重排"
        if ours.get("flight_limit") == "4":
            label = f"{ours['n']} 会话 · 一页门槛与异步预取"
            if ours.get("refill") == "True":
                label += " · 沿用已确认计划补发"
            if ours.get("retired_guard") == "True":
                label += " · 发读前检查退役"
            if pipelined:
                label += " · 终态释放预取槽"
            if progress:
                label = f"{ours['n']} 会话 · 退役页优先回收与推理期间处理存储队列"
            if ours.get("native_admission") == "True":
                if any(r.get("native_admission") != "True" or int(r["admission_changes"]) for r in group):
                    raise ValueError("Inconsistent native admission ablation")
                label = f"{ours['n']} 会话 · 关闭额外准入重排的消融"
            if ours.get("fit_admission") == "True":
                if any(r.get("fit_admission") != "True" for r in group):
                    raise ValueError("Inconsistent backfill protocol")
                label = f"{ours['n']} 会话 · 预算拒绝后尝试一个较小的已就绪候选"
                if ours.get("coordinated") == "True":
                    label = f"{ours['n']} 会话 · 就绪候选按占用与等待排序，逾期预取有条件让行"
                if ours.get("device_retire") == "True":
                    if any(r.get("device_retire") != "True" for r in group):
                        raise ValueError("Inconsistent device retirement protocol")
                    label = f"{ours['n']} 会话 · GPU 同级可驱逐叶优先回收退役会话"
        lines.extend([f"## {label}　第 {ours['repeat']} 轮　{key}", ""])
        size, = {int(parity[r["run_id"]]["cpu_jobs"]) for r in group}
        if any(int(r.get("obsolete_issues") or 0) for r in group):
            lines.extend(["**故障诊断组**　存在退役后发出的纯预取，不能用作修复后的有效性证据。", ""])
        if key == "7656e4b9bd07":
            lines.extend(["**分时运行**　MDD 启动时人为暂停，恢复后补测。两波 I/O 速度不同，不能单独归因于调度。", ""])

        def table(title, columns, values):
            lines.extend([title, "", "| 策略 | " + " | ".join(columns) + " |",
                          "|---|" + "---:|" * len(columns)])
            for row in group:
                name = NAMES.get(row["policy"], row["policy"])
                result = values(row)
                if len(result) != len(columns):
                    raise ValueError(title)
                lines.append("| " + " | ".join([name, *result]) + " |")
            lines.append("")

        def cohort(row):
            part = parity[row["run_id"]]
            reference = parity[ours["run_id"]]

            def gain(metric):
                value = float(part[metric])
                if row is ours or not value:
                    return "—"
                return f"{100 * (1 - float(reference[metric]) / value):+.2f}%"

            return [number(part, "cpu_J_us", 1e-6), gain("cpu_J_us"),
                    number(part, "gpu_due_gate_us", 1e-6), gain("gpu_due_gate_us"),
                    number(part, "gpu_gate_blocked_us", 1e-6), part.get("gpu_cohort_read_pages", "—")]

        table(f"**开局同组，共 {size} 个会话**", ["P1 J 秒", "Ours 降幅", "实机返回至存储就绪 秒",
                                         "Ours 降幅", "同组门控阻塞 秒", "同组完成读页"], cohort)
        table("**整波执行**", ["门控阻塞 秒", "实际读页", "驱逐页", "保护区损失页", "存储传输 秒",
                            "及时传完 / 初缺", "及时确认 / 初缺"],
              lambda r: [number(r, "sum_gate_blocked_us", 1e-6), r["sum_read_pages"], r["freed_pages"],
                         r["protected_losses"], number(r, "sum_transfer_us", 1e-6),
                         r["timely_full_transfer"] + "/" + r["initial_missing"],
                         r["timely_host_confirmed"] + "/" + r["initial_missing"]])
        if ours.get("flight_limit") == "4":
            if ours.get("fit_admission") == "True":
                table("**准入余量核查**", ["满批轮次", "满批时可尝试就绪峰值", "预算拒绝", "有剩余预算", "补位尝试", "实际补位"],
                      lambda r: [r["fit_full_scans"], r["fit_peak_ready_full"], r["fit_rejections"],
                                 r["fit_budget_available"], r["fit_attempts"], r["fit_admitted"]])
                table("**同组真实准入和就绪观测，累计秒**", ["返回至准入", "返回至就绪观测", "入队至首次检查"],
                      lambda r: [number(parity[r["run_id"]], k, 1e-6) for k in
                                 ("gpu_due_admit_us", "gpu_due_gate_us", "gpu_enqueue_check_us")])
                lines.extend(["只读提示可能失效，每次实际补位必须通过原生就绪、行位和预算检查。"
                              "就绪时间仍按原生检查时刻计算。", ""])
                if ours.get("coordinated") == "True":
                    table("**就绪与发读核查**", ["候选排序轮次", "顺序改变", "预取让行决策", "有需求竞争时发出的纯预取"],
                          lambda r: [r["fit_packs"], r["fit_pack_changes"], r["fit_yields"], r["fit_mixed_prefetch"]])
                if ours.get("device_retire") == "True":
                    table("**GPU 原生释放回执**", ["释放次数", "退役页", "未退役页"],
                          lambda r: [r["device_releases"], r["device_retired_pages"], r["device_live_pages"]])
            def milestones(r):
                counts = [r["due_" + k] for k in STAGES]
                if sum(map(int, counts)) != int(r["initial_missing"]):
                    raise ValueError("Missing or duplicate deadline observation")
                return [r["initial_missing"], *counts]

            table("**工具返回时初始缺页会话的进度**", ["初缺", *HEADERS], milestones)
            table("**其中 P1 到期已就绪的会话在实机上的进度**", ["P1 已就绪", *HEADERS],
                  lambda r: matched_progress(r, parity[r["run_id"]]))
            lines.extend(["按输入会话编号匹配。六个阶段互斥，取工具返回时已观测到的最远阶段。"
                          "第二表的子集由各自的 P1 策略决定，仅用来定位预取差距。", ""])
            table("**首次准入后才发起的纯预取**", ["实际发读次数", "实际发读页", "发读前拦截次数", "拦截页"],
                  lambda r: [r[k] for k in ("obsolete_issues", "obsolete_pages", "obsolete_blocked",
                                            "obsolete_blocked_pages")])
            table("**调度执行核查**", ["在途提示峰值", "首个终态至第 5 次提交 ms", "小于 4 页的读次数", "有退役页可用的快照",
                                  "计划队首可发次数", "选序快照"],
                  lambda r: [r["peak_hints"], number(r, "opening_refill_us", .001),
                             r["small_reads"], r["epochs_with_credit"], r["global_head_available"], r["rank_epochs"]])
            if pipelined:
                table("**回执清理核查**", ["已清理登记", "并行清理峰值", "清理期间提交预取"],
                      lambda r: [r[k] or "—" for k in ("registry_ack_count", "peak_registry_acks", "submits_during_ack")])
            if progress:
                table("**主存与存储队列核查**", ["回收退役页", "驱逐活页", "层间处理次数", "层间发读次数", "层间发布次数"],
                      lambda r: [r[k] for k in ("retired_pages_freed", "live_pages_freed", "owner_polls",
                                                "owner_poll_issues", "owner_poll_publications")])
                lines.extend(["层间处理与调度循环共享同一个线程和物理读通道。回执清理表只统计独立的异步清理路径。", ""])
    lines.extend(["推理速度、输出和设备监控只用于排障。不同策略可能生成不同词元，"
                  "配对核对的是相同初态、输入前缀、生成长度、池容量及文件数。"])
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tables", type=Path, default=OUT)
    folder = parser.parse_args().tables
    (folder / "RESULTS.md").write_bytes(render(folder).encode("utf8"))

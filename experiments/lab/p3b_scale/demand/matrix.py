"""Publish only complete, paired owner-progress matrices with common provenance."""
import argparse
import csv
import json
from pathlib import Path

SCALE = Path(__file__).resolve().parents[1]
POLICIES = {"Ours": "Ours", "MDD-Base": "MDD", "TripleKV-Oracle": "TripleKV", "CacheWise": "CacheWise", "A": "Native"}
SIZES = (64, 128, 256)


def read(folder, name):
    with (folder / f"demand_{name}.csv").open(encoding="utf8", newline="") as src:
        return list(csv.DictReader(src))


def collect(folder, runs, keys):
    if len(keys) != len(SIZES) or len(set(keys)) != len(SIZES):
        raise ValueError("Expected three different design fingerprints")
    pairs = {(r["run_id"], r["ref_run_id"]) for r in read(folder, "metrics_pairs") if r["eligible"] == "True"}
    cohort = {r["run_id"]: r for r in read(folder, "parity") if r["scope"] == "visible"}
    waves = read(folder, "metrics")
    records = []
    sources = set()
    for n, key in zip(SIZES, keys, strict=True):
        group = [r for r in waves if r["design_key"] == key]
        rows = {r["policy"]: r for r in group}
        if len(group) != len(POLICIES) or rows.keys() != POLICIES.keys():
            raise ValueError(f"Incomplete or duplicate policies in {key}")
        ours = rows["Ours"]["run_id"]
        for policy, name in POLICIES.items():
            r = rows[policy]
            run = r["run_id"]
            part = cohort[run]
            if run != ours and (ours, run) not in pairs:
                raise ValueError(f"Unaudited pair {run}")
            if (int(r["n"]) != n or r["owner_progress"] != "True" or int(r["obsolete_issues"])
                    or r["lane_error"] or r["control_exceptions"] != "0" or int(r["inference_queue_count"])
                    or int(r["control_queue_count"]) or part["design_key"] != key
                    or part["cpu_jobs"] != cohort[ours]["cpu_jobs"] or r["initial_missing"] != part["initial_missing"]
                    or int(r["retired_pages_freed"]) + int(r["live_pages_freed"]) != int(r["freed_pages"])):
                raise ValueError(f"Invalid measurement {run}")
            design = json.loads((runs / run / "design.json").read_bytes())
            if design["source"]["owner_progress"]["inputs"]["progress.py"] != design["owner_progress"]:
                raise ValueError(f"Owner and client mismatch {run}")
            common = {k: design[k] for k in ("source", "versions", "engine_args", "model_sha256",
                                              "batch", "flight_limit", "registry_ack_limit", "refill", "pipelined")}
            sources.add(json.dumps(common, sort_keys=True))
            components = {k + "_s": float(part["gpu_" + k + "_us"]) / 1e6 for k in
                          ("due_enqueue", "enqueue_check", "first_cycle_blocked", "first_cycle_ready_gaps")}
            if abs(sum(components.values()) - float(part["gpu_due_gate_us"]) / 1e6) > .000001:
                raise ValueError(f"Unbalanced readiness clock {run}")
            records.append(dict(n=n, design=key, policy=name, cohort=int(part["cpu_jobs"]),
                                J_s=float(part["cpu_J_us"]) / 1e6, ready_s=float(part["gpu_due_gate_us"]) / 1e6,
                                **components,
                                blocked_s=float(part["gpu_gate_blocked_us"]) / 1e6,
                                cohort_pages=int(part["gpu_cohort_read_pages"]), read_pages=int(r["sum_read_pages"]),
                                retired_pages=int(r["retired_pages_freed"]), live_pages=int(r["live_pages_freed"]),
                                protected_losses=int(r["protected_losses"]), initial_missing=int(r["initial_missing"]),
                                timely_transfers=int(r["timely_full_transfer"]), confirmed=int(r["timely_host_confirmed"]),
                                poll_issues=int(r["owner_poll_issues"]), publications=int(r["owner_poll_publications"]),
                                control_errors=int(r["control_errors"]), run_id=run))
    if len(sources) != 1:
        raise ValueError("The execution environment changed between waves")
    return records


def render(records):
    lines = ["# P3b 同一执行器上的五策略对照", "",
             "Copilot 冻结输入，每档每种策略一波，12 对均通过初态、输入前缀、输出长度、缓存池和文件数核验。"
             "不同策略可能生成不同词元。所有波次共用一个物理读通道。", "",
             "[调度汇总数据](main.csv) · [复现说明](../demand/README.md) · [分阶段记录](RESULTS.md) · "
             "[配对核验](demand_pairs.csv) · [运行状态](demand_attempts.csv)", "",
             "主表比较开局未完全驻留 GPU 的同一组会话。P1 单轮回放将开局可见容量固定，目标为累计恢复等待 J。"
             "实机累计从工具返回到首次准入前最后一次观察到存储就绪的时间，含排队与轮询。"
             "门控阻塞只从引擎观察到未就绪时计起，和前一列有重叠。降幅为 Ours 相对该行基线的变化，正值表示 Ours 等得更短。", ""]
    for n in SIZES:
        rows = [r for r in records if r["n"] == n]
        ours, = (r for r in rows if r["policy"] == "Ours")
        lines += [f"## {n} 会话，开局同组 {ours['cohort']} 个，设计 `{ours['design']}`", "",
                  "| 策略 | P1 J 秒 | Ours 降幅 | 实机累计就绪时间 秒 | Ours 降幅 | 门控阻塞 秒 | 同组读页 |",
                  "|---|---:|---:|---:|---:|---:|---:|"]
        for r in rows:
            def gain(k):
                return "—" if r is ours or not r[k] else f"{100 * (1 - ours[k] / r[k]):+.2f}%"
            lines.append(f"| {r['policy']} | {r['J_s']:.2f} | {gain('J_s')} | {r['ready_s']:.2f} | "
                         f"{gain('ready_s')} | {r['blocked_s']:.2f} | {r['cohort_pages']} |")
        lines += ["", "**同组累计就绪时间分解，单位为秒**", "",
                  "| 策略 | 工具返回至入队 | 入队至首次检查 | 已观察到的阻塞 | 就绪后重新阻塞前的间隔 |",
                  "|---|---:|---:|---:|---:|"]
        for r in rows:
            lines.append(f"| {r['policy']} | {r['due_enqueue_s']:.2f} | {r['enqueue_check_s']:.2f} | "
                         f"{r['first_cycle_blocked_s']:.2f} | {r['first_cycle_ready_gaps_s']:.2f} |")
        lines += ["", "**整波执行**", "",
                  "| 策略 | 读页 | 回收退役页 | 驱逐活页 | 保护区损失页 | 及时传完 / 初缺 | 及时确认 / 初缺 |",
                  "|---|---:|---:|---:|---:|---:|---:|"]
        for r in rows:
            lines.append(f"| {r['policy']} | {r['read_pages']} | {r['retired_pages']} | {r['live_pages']} | "
                         f"{r['protected_losses']} | {r['timely_transfers']}/{r['initial_missing']} | "
                         f"{r['confirmed']}/{r['initial_missing']} |")
        lines.append("")
    lines += ["分解只计首次准入之前，四列相加等于主表的实机累计就绪时间，显示精度会带来舍入差。"
              "首次检查取决于引擎何时扫描到该请求，检查前存储也可能已经在工作。"
              "主表门控阻塞包括重新入队后的等待，不能当成纯 I/O 用时。", "",
              "及时传完按工具返回前已完成整段缺页传输计，及时确认按已收到完整主存回执计。"
              "Native 没有主动预取。控制器可在数据传完之后才观察到回执。"
              "活页按尚未首次准入定义，含策略允许驱逐的非保护页。", "",
              "三个档位的回放使用已参与调试的输入，不能据单波排名推断稳定优势或统计显著性。"]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("keys", nargs=3, help="64, 128, 256 design keys, respectively")
    cli.add_argument("--tables", type=Path, default=SCALE / "flight")
    cli.add_argument("--runs", type=Path, default=SCALE / "runs/flight")
    args = cli.parse_args()
    records = collect(args.tables, args.runs, args.keys)
    with (args.tables / "main.csv").open("w", newline="", encoding="utf8") as out:
        writer = csv.DictWriter(out, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    (args.tables / "MAIN.md").write_bytes(render(records).encode("utf8"))

"""Assemble the four vector charts and contextual notes into a two-page Chinese report."""
import sys

import fitz

from common import CPU, DATASETS, REDESIGN, cpu_rows, key, output, read

sys.path.insert(0, str(REDESIGN.parents[1] / "figures/comparison"))
from style import INK, SUB, TEAL, Panel  # noqa: E402

W, H, LEFT = 760, 1075, 49


def sheet(number, topic):
    s = Panel(H, W)
    s.text(LEFT, 33, "Agentic KV Cache    /    MDD 对照", 11.5, TEAL, True)
    s.right(W-LEFT, 33, f"{topic}     ·     {number} / 2", 11, SUB)
    s.line(LEFT, 52, W-LEFT, 52)
    return s


def lines(s, y, *notes):
    for i, note in enumerate(notes):
        s.text(LEFT, y+21*i, note, 12, SUB, limit=W-2*LEFT)


def append(doc, s, dest, charts):
    with fitz.open(stream=s.pdf(), filetype="pdf") as text:
        doc.insert_pdf(text)
    page = doc[-1]
    labels = [fitz.Rect(word[:4]) for word in page.get_text("words")]
    for name, top in charts:
        with fitz.open(dest / f"{name}.pdf") as chart:
            rect = chart[0].rect
            rect += (34, top, 34, top)
            assert not any(rect.intersects(box) for box in labels), f"{name} overlaps a caption"
            page.show_pdf_page(rect, chart, 0)


def first_page(dest, doc):
    rows = [r for r in read(dest / "02_mdd_controls.csv") if r["source"] == "all"]
    base, _, _, matched = rows
    rank = read(dest / "01_cpu_ranking.csv")
    for col in ("J_us", *(ds+"_us" for ds in DATASETS)):
        order = sorted(rank, key=lambda r: int(r[col]))
        assert [r["policy"] for r in order[:2]] == ["Ours", "MDD-Base"]
        assert next(r["policy"] for r in order[2:] if r["policy"] != "A") == "CacheWise"
    policies = [r["policy"] for r in rank if r["policy"] != "Ours"]
    cases = cpu_rows()
    active = [v for v in cases.values() if v["Ours"] or any(v[p] for p in policies)]
    best = [min(v[p] for p in policies) for v in active]
    top = sum(v["MDD-Base"] == t for v, t in zip(active, best))
    beaten = sum(v["Ours"] < t for v, t in zip(active, best))
    first = {key(r): int(r["J_us"]) for ds in DATASETS
             for r in read(CPU.parent / ds.lower() / "runs.csv") if r["policy"] == "Ours"}
    controls = {key(r): int(r["J_us"]) for ds in DATASETS
                for r in read(CPU.parent / ds.lower() / "runs.csv") if r["policy"] == "MDD-Base"}
    assert first.keys() == controls.keys() == cases.keys() and len(controls) == int(base["n"])
    assert all(cases[k]["MDD-Base"] == v for k, v in controls.items())
    assert sum(controls.values()) == int(base["baseline_us"])
    initial = 100*(1-sum(first.values())/sum(controls.values()))
    pilot = REDESIGN.parent / "lab/results/pilot-native/c9393783dec2/summary.csv"
    trial, = [r for r in read(pilot) if r["dataset"] == "ALL" and r["metric"] == "J_us"
              and r["subject"] == "Ours" and r["control"] == "MDD-Base"]
    s = sheet(1, "CPU 多轮回放")
    s.text(LEFT, 87, "在 CPU 主表的九个对照中，MDD-Base 累计等待最低", 20, INK, True)
    lines(s, 122, f"三个来源上，修订版均排第一。与 MDD-Base 相比，首轮 Ours 累计少等 {initial:.2f}%，修订版少等 {float(base['saved_pct']):.2f}%。",
          "MDD 是经典调度规则。单独比较七种论文策略的适配实现，三个来源上累计等待最低的都是 CacheWise。")
    append_charts = [("01_cpu_ranking", 153), ("02_mdd_controls", 645)]
    lines(s, 496, f"修订版对 MDD-Base 取得 {base['wins']} 胜、{base['ties']} 平、{base['losses']} 负。{base['both_zero']} 个平局中，双方的额外等待均为零。",
          f"在出现等待的 {len(active)} 个条件中，MDD-Base 有 {top} 次是最优外部基线。修订版有 {beaten} 次同时胜过九个外部基线。",
          "每个来源只有两个会话包，跨并发、容量和带宽复用。修订版是在看到首轮数据后提出的。")
    s.line(LEFT, 554, W-LEFT, 554)
    s.text(LEFT, 587, f"双方使用相同执行规则和返回序保底后，差距缩至 {float(matched['saved_pct']):.4f}%", 18, INK, True)
    lines(s, 620, "四行的 Ours 均为修订版。MDD 依次加入精确驻留、缺页返回时重排与读序保护、返回顺序保底。")
    lines(s, 910, "降幅按双方累计等待之差除以对照累计等待计算。正值表示修订版少等，胜负按每个条件的原始微秒值计算。")
    s.line(LEFT, 940, W-LEFT, 940)
    s.text(LEFT, 969, "另一次 128 会话预实验", 13, TEAL, True)
    lines(s, 996, f"在 Copilot、FreeInferenceXL、TraceLabXL 的 {trial['conditions']} 个条件中，修订版相对 MDD-Base 仅少等 {float(trial['reduction_pct']):.3f}%，",
          f"取得 {trial['wins']} 胜、{trial['ties']} 平、{trial['losses']} 负。这批数据用于探索高并发情形，单独统计。")
    append(doc, s, dest, append_charts)


def second_page(dest, doc):
    b = read(dest / "02b_matched_balance.csv")[-1]
    mechanism = read(REDESIGN / "resource/results/diagnostic/mechanism.csv")
    clocks = [r for r in mechanism if r["policy"] == "MDD-Exact" and r["source_policy"] != "flat"
              and r["batch"] == "16"]
    assert len(clocks) == 28 and all(r["same_events_as_Ours"] == "True" for r in clocks)
    physical = read(dest / "03_physical.csv")
    for name, leader in (("P3a", "CacheWise"), ("P3b", "TripleKV-Oracle")):
        methods = [r["policy"] for r in physical if r["panel"] == name]
        assert methods[0] == leader and methods[2] == "Ours" and methods.index("MDD-Exact") > 2
    s = sheet(2, "条件差异与实测")
    s.text(LEFT, 86, f"规则对齐后，{b['wins']} 个条件的收益与 {b['losses']} 个条件的损失几乎抵消", 19, INK, True)
    lines(s, 118, f"修订版在胜出时共省下 {int(b['gross_saved_us'])/1e6:.2f} 秒，在落后时多等 {int(b['gross_extra_us'])/1e6:.2f} 秒，净省 {int(b['net_saved_us'])/1e6:.3f} 秒。只有 TraceLab 的净节省为正。")
    s.line(LEFT, 406, W-LEFT, 406)
    s.text(LEFT, 436, "首轮 Ours 在两项实测中都排第三", 19, INK, True)
    lines(s, 468, "真实文件回放由 CacheWise 领先，单卡推理由 TripleKV-Oracle 领先。每个条件下，各策略只运行一次。")
    lines(s, 1030, f"在两个紧容量快照上，用同一组 {len(clocks)} 条文件交付序列、每批最多 16 页回放，首轮 Ours 和 MDD-Exact 的事件完全相同。",
          "修订版的文件复测未包含 MDD，单卡也未复测修订版。首轮实测仅供判断当时各策略的表现。")
    append(doc, s, dest, [("02b_matched_balance", 135), ("03_physical", 477)])


if __name__ == "__main__":
    directory = output()
    with fitz.open() as report:
        first_page(directory, report)
        second_page(directory, report)
        report.set_toc([[1, "CPU 主表与 MDD 对照", 1], [1, "逐条件损益和首轮实测", 2]])
        report.set_metadata({"title": "KV 缓存恢复调度 | Ours 与 MDD 的比较", "author": "Agentic-KVCache"})
        report.save(directory / "mdd_results.pdf", garbage=4, deflate=True)

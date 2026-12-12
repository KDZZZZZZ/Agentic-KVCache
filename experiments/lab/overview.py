"""Check paired protocols, export ranking and per-pack results, build offline HTML."""

import csv
import gzip
import json
from collections import defaultdict
from html import escape
from pathlib import Path

import bench
import engine as e
import formal
import matrix

OUT = e.LAB / "overview"
PANELS = {
    "P1a": ("transfer/results/ba60ff8747c1", 81, "12 会话，容量和读速交叉"),
    "P1b": ("transfer/results/ba60ff8747c1", 324, "8 至 20 会话，固定绝对容量"),
    "P1c": ("results/formal-p1c/2fa7a8bc7045", 197, "8 至 64 会话，相对容量扫描"),
    "P1d": ("results/formal-p1d/804bd6a46927", 63, "128 会话，七档资源"),
    "P2b": ("results/formal-matched/5e882be5b683", 260, "统一执行规则"),
    "执行": ("results/formal-execution/088ff87417ea", 260, "一次关闭一个执行开关"),
    "搜索": ("results/supplement-search/829fce5b07b9", 81, "12 会话，选型后补充实验"),
}
SOURCES = ("Copilot", "FreeInferenceXL", "TraceLabXL")
TOTAL = "全部"
COLS = (*SOURCES, TOTAL)


def read(panel):
    source, count, _ = PANELS[panel]
    folder = e.LAB / source
    manifest = matrix.read(folder / "manifest.json")
    if any(e.sha(folder / f) != v for f, v in manifest["files"].items()):
        raise ValueError(f"Report changed: {folder}")
    cases: dict[tuple, dict[str, int]] = defaultdict(dict)
    with (folder / "runs.csv").open(encoding="utf8") as f:
        for r in csv.DictReader(f):
            if "protocol" in r and (
                r["protocol"] != panel or r["stage"] != "closed" or r["batch"] != "16"
            ):
                continue
            key = (r["dataset"], r["pack"], int(r["n"]), float(r["cap_x"]), float(r["speed_x"]))
            if r["method"] in cases[key] or int(r["recoveries"]) != 6 * key[2]:
                raise ValueError(f"Duplicate or incomplete recovery: {key}")
            cases[key][r["method"]] = int(r["J_us"])
    if len(cases) != count or len({tuple(sorted(c)) for c in cases.values()}) != 1:
        raise ValueError(f"Incomplete pairing: {panel}")
    return cases


def coverage(views):
    """Check report fingerprints and count reused pack prefixes only once."""
    rows = []
    frozen = {}
    ids = {}
    for data in formal.DATA:
        path = formal.HOLD / f"{data}.json.gz"
        info = matrix.read(formal.HOLD / f"{data}.manifest.json")
        sha = e.sha(path)
        if sha != info["file_sha256"]:
            raise ValueError(f"Changed holdout source: {path}")
        frozen[e.relative(path)] = sha
        sets = json.loads(gzip.decompress(path.read_bytes()))["sets"]
        tests = {k: [r["session_id"] for r in sets[k]] for k in ("test1", "test2", "test3")}
        all_ids = [sid for pack in tests.values() for sid in pack]
        if len(set(all_ids)) != len(all_ids) or set(all_ids).intersection(r["session_id"] for r in sets["cal"]):
            raise ValueError(f"Overlapping holdout sessions: {path}")
        ids[info["dataset"]] = (tests, len(all_ids), sha)
    for panel, table in views.items():
        if not panel.startswith("P1"):
            continue
        report = matrix.read(e.LAB / PANELS[panel][0] / "manifest.json")
        if report.get("inputs", report.get("data")) != frozen:
            raise ValueError(f"Unexpected P1 source files: {panel}")
        if any(dataset not in ids for dataset, *_ in table):
            raise ValueError(f"Unknown holdout source: {panel}")
        for source in SOURCES:
            tests, size, sha = ids[source]
            cases = [(pack, n) for d, pack, n, _, _ in table if d == source]
            if not cases or any(k not in tests or not 0 < n <= len(tests[k]) for k, n in cases):
                raise ValueError(f"Invalid holdout prefix: {panel} {source}")
            used = {sid for k, n in cases for sid in tests[k][:n]}
            rows.append(dict(panel=panel, dataset=source, conditions=len(cases), sessions_used=len(used),
                             test_pool=size, data_sha256=sha))
    return rows


def stats(panel, source, pack, sample, control):
    comp = [
        (r["Ours"], min(r[m] for m in e.EXTERNAL) if control == "Best-per-cell" else r[control])
        for r in sample
    ]
    ours, other = map(sum, zip(*comp))
    return dict(
        panel=panel,
        dataset=source,
        pack=pack,
        control=control,
        conditions=len(comp),
        wins=sum(x < y for x, y in comp),
        ties=sum(x == y for x, y in comp),
        losses=sum(x > y for x, y in comp),
        both_zero=sum(x == y == 0 for x, y in comp),
        ours_us=ours,
        other_us=other,
        reduction_pct=round(100 * (1 - ours / other), 6) if other else "",
        worst_extra_us=max(0, max(x - y for x, y in comp)),
    )


def evaluate():
    rows: list[dict] = []
    losses = []
    views = {panel: read(panel) for panel in PANELS}
    for panel, table in views.items():
        controls = [m for m in next(iter(table.values())) if m != "Ours"]
        if panel.startswith("P1"):
            controls.append("Best-per-cell")
            for key, r in table.items():
                winner = min(e.EXTERNAL, key=r.__getitem__)
                if r["Ours"] > r[winner]:
                    losses.append(
                        dict(
                            panel=panel,
                            dataset=key[0],
                            pack=key[1],
                            n=key[2],
                            capacity_x=key[3],
                            speed_x=key[4],
                            ours_us=r["Ours"],
                            mdd_us=r["MDD-Base"],
                            external=winner,
                            best_us=r[winner],
                        )
                    )
        for src in COLS:
            for pack in ("all", "test1", "test2", "test3"):
                sample = [
                    r
                    for k, r in table.items()
                    if (src == TOTAL or k[0] == src) and (pack == "all" or k[1] == pack)
                ]
                rows.extend(stats(panel, src, pack, sample, m) for m in controls)
    combined = views["P1c"] | views["P1d"]
    if set(combined) != set(views["P2b"]) or set(combined) != set(views["执行"]):
        raise ValueError("Ablation conditions differ")
    for k, r in combined.items():
        if not r["Ours"] == views["P2b"][k]["Ours"] == views["执行"][k]["Ours"]:
            raise ValueError("Main policy drift")
    return rows, losses, coverage(views)


STYLE = """body{font:16px/1.55 'Microsoft YaHei UI',sans-serif;background:#f3f5f7;color:#152a3d;margin:0}
main{max-width:1060px;margin:auto;padding:35px 22px} h1,h2,h3{letter-spacing:.01em;line-height:1.3}
h1{font-size:30px;margin:6px 0 14px}h2{font-size:20px}p{margin:12px 0 18px}section,details{background:white;margin:16px 0;border:1px solid #d4dee4;border-radius:10px;padding:14px 22px;overflow:auto}
summary{cursor:pointer;font-weight:700}table{width:100%;text-align:right;border-collapse:collapse;font-variant-numeric:tabular-nums;font-size:15px;white-space:nowrap}td,th{padding:9px 11px;border-bottom:1px solid #e5eaef}td:first-child,th:first-child{text-align:left}th,small{color:#4b6375;font-size:14px}
.pos{background:linear-gradient(to right,#d1f1e7 var(--x),transparent var(--x));color:#075d52;font-weight:600}.neg{color:#ad4025;background:#fff0e7}
a{color:#146b85} .kicker{color:#166f6a;font-weight:bold;font-size:14px;letter-spacing:1.5px}strong{color:#0a635b}tr:hover{background:#f2f5f8}
@media(max-width:700px){main{padding:16px 10px}section,details{padding:12px}h1{font-size:25px}}"""


def html(rows, sources):
    summary = {(r["panel"], r["dataset"], r["control"]): r for r in rows if r["pack"] == "all"}
    p1d = [r for r in sources if r["panel"] == "P1d"]
    used = sum(r["sessions_used"] for r in p1d)
    available = sum(r["test_pool"] for r in p1d)

    def line(label, panel, m, bars=False):
        vs = [summary[panel, s, m] for s in COLS]
        last = vs[-1]
        cells = []
        for r in vs:
            x = r["reduction_pct"]
            if x == "":
                cells.append("<td>—</td>")
            else:
                cls = "neg" if x < 0 else "pos" if bars and x else ""
                cells.append(
                    f'<td class="{cls}" style="--x:{min(100, max(0, x * 4)):.2f}%">{x:+.2f}%</td>'
                )
        return (
            f"<tr><td>{escape(label)}</td>"
            + "".join(cells)
            + f"<td>{last['wins']} / {last['ties']} / {last['losses']}</td><td>{last['both_zero']}</td></tr>"
        )

    header = "<table><thead><tr><th>比较项</th><th>Copilot</th><th>FreeInferenceXL</th><th>TraceLabXL</th><th>合计</th><th>胜 / 平 / 负</th><th>共同零等待</th></tr></thead><tbody>"
    end = "</tbody></table>"
    panels = "".join(
        line(f"{code} · {PANELS[code][1]} 个条件", code, "MDD-Base", True) for code in list(PANELS)[:4]
    )
    checks = "".join(
        line(m, p, m, True)
        for p in ("P2b", "执行")
        for m in (
            ["MDD-Exact", "Marginal+guard", "E+guard", "NoReturnGuard"]
            if p == "P2b"
            else ["NoRefresh", "NoProtection"]
        )
    )
    detail = ""
    for p, (src, _, label) in PANELS.items():
        if p == "执行":
            continue
        methods = [m for code, s, m in summary if (code, s) == (p, TOTAL)]
        methods.sort(key=lambda m: summary[p, TOTAL, m]["other_us"])
        detail += f"<details><summary>{p}　{label}</summary>{header}" + "".join(
            line(m, p, m) for m in methods
        )
        detail += end + f'<p><a href="../{src}/runs.csv">逐条件数据</a></p></details>'
    return f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>KV 恢复调度 · 三来源配对评测</title><style>{STYLE}</style><main>
<div class="kicker">KV 恢复调度　 /　2026.12.12　 /　六轮闭环</div>
<h1>128 会话下，Ours 相比 MDD-Base 少等 3.90%</h1>
<p><strong>P1a–P1d 统一使用新测试包。</strong> GitHub Copilot、FreeInferenceXL 与 TraceLabXL 共留出 {available:,} 个会话。
128 会话组实际覆盖 {used:,} 个不同会话。P1a、P1b 沿用早期资源设置。<a href="coverage.csv">核对来源、会话数和文件哈希</a></p>
<p>每个来源有三个会话互不重叠的包，每包七个资源点。63 个条件中，双方有 38 个都无需等待，其余 25 个条件中 Ours 赢了 24 个。Copilot 第二包在 0.75 倍容量和半速读取时多等了 312.05 秒。</p>
<section><h2>完整策略与 MDD-Base 比较</h2>{header}{panels}{end}
<p><small>各列是 1 − ΣJ(Ours) / ΣJ(对照)。正值表示主算法少等，橙色表示多等。条形以 25% 为满格。合计按等待总量加权。不同协议复用会话，不能将四行当成互不相关的样本。</small></p></section>
<section><h2>哪些改动影响了结果</h2><p>P1c 与 P1d 共 260 个条件。保留相同执行规则时，旧评分加返回序保底（E+guard）与 Ours 在全部条件下总等待相同。关闭前序保护带来的差异最大。</p>{header}{checks}{end}
<p><small>Marginal+guard 去除后缀项，NoReturnGuard 去除正代价返回序保底。NoRefresh 和 NoProtection 分别关闭缺页返回重排与前序保护。各项差异不能相加。</small></p></section>
<h2>展开查看全部对照</h2><p>每张表按对照的累计等待从低到高排序。Best-per-cell 每个条件都取九个外部方法中事后最优的结果。搜索补充实验只使用 12 会话。</p>
{detail}<p><a href="by_pack.csv">按包与全体的配对统计</a>　<a href="losses.csv">落后于当场最佳外部方法的条件</a>　<a href="../RESULTS.md">实验报告</a></p>
<small>公开会话经过对齐生成受控负载，时间来自模拟事件钟。未将 256 至 1,024 请求的独立快照或实机读盘计入闭环。</small></main></html>"""


def main():
    formal.check_selection()
    rows, losses, sources = evaluate()
    OUT.mkdir(exist_ok=True)
    bench.write_csv(OUT / "by_pack.csv", rows)
    bench.write_csv(OUT / "losses.csv", losses)
    bench.write_csv(OUT / "coverage.csv", sources)
    (OUT / "index.html").write_text(html(rows, sources), encoding="utf8")
    matrix.dump(
        OUT / "manifest.json",
        dict(
            script=e.sha(Path(__file__)),
            inputs={p: e.sha(e.LAB / v[0] / "runs.csv") for p, v in PANELS.items()},
            files={p: e.sha(OUT / p) for p in ["by_pack.csv", "losses.csv", "coverage.csv", "index.html"]},
        ),
    )
    for r in rows:
        if (
            r["panel"].startswith("P1")
            and r["pack"] == "all"
            and r["dataset"] == TOTAL
            and r["control"] in ("MDD-Base", "Best-per-cell")
        ):
            print(r["panel"], r["control"], r["wins"], r["ties"], r["losses"], r["reduction_pct"])


if __name__ == "__main__":
    main()

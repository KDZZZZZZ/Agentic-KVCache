"""Build a self-contained P3 comparison from audited summaries, without launching a server."""
import csv
from html import escape
from pathlib import Path

HERE = Path(__file__).resolve().parent
FILES = HERE.parent / "p3a_scale/results/e77b0d9308ae/summary.csv"
POLICIES = {"A": "Native", "TripleKV-Oracle": "TripleKV-Oracle", "MDD-Base": "MDD-Base", "Ours": "Ours"}
Row = dict[str, str]


def labels(group: dict[str, Row]) -> dict[str, str]:
    return POLICIES | {name: escape(name) for name in sorted(group.keys() - POLICIES.keys())}


def read(path: Path) -> list[Row]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def paired(pair: Row | None, n: int) -> str:
    if pair is None:
        return '<span class="muted">待配对</span>'
    checks = {"same_warm": "预热", "same_lengths": "长度", "same_lcp": "公共前缀", "same_pools": "页池",
              "same_file_count": "文件数"}
    issues = [label + "不同" for key, label in checks.items() if pair[key] != "True"]
    differing = int(pair["outputs_differ"])
    if differing:
        issues.append(f"输出不同 {differing}/{n}")
    if issues:
        return '<span class="warn">' + " · ".join(issues) + "</span>"
    return '<span class="ok">一致</span>'


def opening(group: dict[str, Row]) -> str:
    if not group or next(iter(group.values()))["initial"] != "ready":
        return ""

    def ms(value: str) -> str:
        return f"{int(value)/1000:,.2f}" if value else "—"

    items = []
    for name, label in labels(group).items():
        if name not in group:
            continue
        r = group[name]
        css = "ours" if name == "Ours" else ""
        items.append(f"""<tr class="{css}"><th>{label}</th>
          <td>{r['first_jobs']} / {r['first_missing']}</td><td>{ms(r['first_decision_us'])}</td>
          <td>{r['pins_before_prefetch'] or '—'}</td><td>{ms(r['first_prefetch_us'])}</td>
          <td>{r['due_by_first_prefetch'] or '—'}</td><td>{ms(r['second_snapshot_us'])}</td>
          <td>{r['second_missing'] or '—'}</td></tr>""")
    return f"""<details open><summary>首轮调度与预取时机</summary>
      <p>首次预取和第二次观测均从统一挂起时刻开始计时，单位为毫秒。首次决策只计求解时长。
      已到期数按首次提交主动预取的时刻统计，包含当时已完成的会话。未发起预取时显示横线。</p>
      <div class="scroll"><table><thead><tr><th>策略</th><th>初始待恢复 / 缺页</th>
      <th>首次决策耗时</th><th>预取前保护数</th><th>首次预取时刻</th><th>当时已到期</th>
      <th>第二次观测时刻</th><th>当时缺页</th></tr></thead>
      <tbody>{''.join(items)}</tbody></table></div></details>"""


def candidate_table(group: dict[str, Row], comparisons: list[Row], n: int) -> str:
    extra = sorted(group.keys() - POLICIES.keys())
    if not extra:
        return ""
    refs = {(p["policy"], p["control"]): p for p in comparisons}
    items = []
    for name in extra:
        cells = []
        for ref in ("Ours", "MDD-Base"):
            pair = refs.get((name, ref))
            if not pair or ref not in group:
                cells.append('<td class="muted" colspan="3">待配对</td>')
                continue
            for metric in ("sum_return_first_us_gain_pct", "sum_return_end_us_gain_pct"):
                gain = pair[metric]
                cells.append(f"<td>{float(gain):+.2f}%</td>" if gain else "<td>—</td>")
            cells.append(f"<td>{paired(pair, n)}</td>")
        items.append(f"<tr><th>{escape(name)}</th>{''.join(cells)}</tr>")
    return f"""<details open><summary>候选相对同一设计下两种对照的整包累计耗时降幅</summary>
      <p>正值表示候选耗时更短。输出和预热等条件逐对核查，控制错误和动作数见上表。</p>
      <div class="scroll"><table><thead><tr><th>候选</th><th colspan="3">相对 Ours</th>
      <th colspan="3">相对 MDD-Base</th></tr><tr><th></th>
      <th>至首词元</th><th>至结束</th><th>核对</th><th>至首词元</th><th>至结束</th><th>核对</th>
      </tr></thead><tbody>{''.join(items)}</tbody></table></div></details>"""


def wave(n: int, design: str, rows: list[Row], pairs: list[Row], candidates: list[Row]) -> str:
    group = {r["policy"]: r for r in rows}
    if len(group) != len(rows):
        raise ValueError(f"Duplicate condition in {design}")
    refs = {p["control"]: p for p in pairs if p["design_key"] == design and int(p["n"]) == n}
    peak = max((int(r["sum_return_first_us"]) for r in rows), default=0) or 1
    data = []
    for name, label in labels(group).items():
        r = group.get(name)
        if not r:
            data.append(f'<tr><th>{label}</th><td class="muted" colspan="10">尚无完整波次</td></tr>')
            continue
        total = int(r["sum_return_first_us"])
        lag = int(r["sum_submit_lag_us"])
        if not 0 <= lag <= total or int(r["restores_measured"]) != n:
            raise ValueError(f"Inconsistent wave in {design} / {name}")
        obs = f'{int(r["observed_multi"])}/{int(r["snapshots"])}'
        plans = "仅观测" if name == "A" else f'{int(r["multi_missing"])}/{int(r["solver_calls"])}'
        err = int(r["control_errors"])
        unavailable = int(r["unavailable_residency_responses"])
        check = "配对参照" if name == "Ours" else paired(refs.get(name) if "Ours" in group else None, n)
        css = "ours" if name == "Ours" else ""
        color = "warn" if err or unavailable else ""
        audit = {"verified": f"已核对 {r['p1_checked']}", "native": "原生", "no-plans": "无计划"}.get(
            r.get("p1_status", ""), '<span class="warn">未核验</span>')
        data.append(f"""<tr class="{css}"><th>{label}</th>
          <td><div class="track" aria-hidden="true"><i style="width:{lag/peak:.5%}"></i>
          <b style="width:{(total-lag)/peak:.5%}"></b></div></td>
          <td><strong>{total/1e6:,.3f}</strong></td><td>{lag/1e6:,.3f}</td>
          <td>{int(r['sum_return_end_us'])/1e6:,.3f}</td>
          <td>{obs}</td><td>{plans}</td><td>{r['completed_pins']} / {r['completed_prefetches']} / {r['completed_demotes']}</td>
          <td class="{color}">{err} / {unavailable}</td><td>{audit}</td><td>{check}</td></tr>""")
    group_id = escape(rows[0]["pack"]) + " · " + escape(design) if rows else "暂无实测汇总"
    mode = ""
    if rows:
        mode = " · L3 齐备" if rows[0]["initial"] == "ready" else " · 直接轮询，仅诊断"
        dispatch, = {r.get("dispatch", "serial") for r in rows}
        mode += " · " + ("旧版串行" if dispatch == "serial" else escape(dispatch))
    comparisons = [p for p in candidates if p["design_key"] == design and int(p["n"]) == n]
    return f"""<section><header><h2>{n} 会话{mode}</h2><small>{group_id}</small>
      <strong class="count">{len(group)} 组完成</strong></header>
      <div class="scroll"><table><thead><tr><th>策略</th><th>应返回至首 token</th>
      <th>累计秒数 ↓</th><th>其中等候提交</th><th>至结束累计秒数</th><th>多缺页观测</th>
      <th>多缺页规划</th><th>完成保护 / 预取 / 降级</th><th>控制错误 / 查询失败</th>
      <th>P1 计划复核</th><th>与 Ours 核对</th></tr></thead>
      <tbody>{''.join(data)}</tbody></table></div>{candidate_table(group, comparisons, n)}{opening(group)}</section>"""


def file_replay(rows: list[Row]) -> str:
    body = []
    for n in (12, 32, 64, 128):
        sample = [r for r in rows if int(r["n"]) == n]
        values = {(r["policy"], int(r["repeat"])): int(r["J_us"]) for r in sample}
        methods = ("A", "MDD-Base", "Ours")
        expected = {(method, rep) for method in methods for rep in range(3)}
        if len(sample) != len(expected) or set(values) != expected:
            body.append(f'<tr><th>{n}</th><td class="muted" colspan="6">三轮配对未齐</td></tr>')
            continue
        totals = [sum(values[m, i] for i in range(3)) for m in methods]
        missing, = {int(r["initial_missing"]) for r in sample}
        scores = "".join(f"<td>{s/3e6:,.3f}</td>" for s in totals)
        changes = []
        for base in totals[:2]:
            if not base:
                changes.append("<td>—</td>")
                continue
            gain = 100 * (1 - totals[2] / base)
            color = "ok" if gain >= 0 else "warn"
            changes.append(f'<td class="{color}">{gain:+.2f}%</td>')
        body.append(f'<tr><th>{n}</th><td>{missing}</td>{scores}{"".join(changes)}</tr>')
    return f"""<section><div class="eyebrow">P3a　/　HiCacheFile</div>
    <h2>文件回放 · 整包累计额外等待</h2>
    <p>页数和时间按 1/128 缩放。每个条件重复三次，下表取整包等待的三轮均值，单位为秒。
    降幅按三轮总量计算，正值表示 Ours 少等。文件读取受系统缓存影响，不能当作物理 SSD 流量或推理耗时。</p>
    <div class="scroll"><table><thead><tr><th>会话数</th><th>初始缺页会话</th><th>按需读取 A</th>
    <th>MDD-Base</th><th>Ours</th><th>相对 A 降幅</th><th>相对 MDD 降幅</th></tr></thead>
    <tbody>{''.join(body)}</tbody></table></div></section>"""


CSS = """
*{box-sizing:border-box}body{background:#f3f5f8;color:#182e43;margin:0;font:15px/1.65 system-ui,"Microsoft YaHei",sans-serif}
main{max-width:1220px;margin:auto;padding:40px 24px}h1,h2{margin:0;letter-spacing:-.025em;line-height:1.4}
h1{font-size:clamp(26px,3vw,38px)}h2{font-size:23px}p{color:#526678;max-width:1010px;margin:10px 0}
.eyebrow{font-size:13px;font-weight:750;color:#187569;letter-spacing:.09em;margin:0 0 7px}
section{background:white;border:1px solid #dce3ea;border-radius:14px;margin:18px 0;padding:22px 24px;break-inside:avoid}
header,.legend{display:flex;align-items:center;gap:12px;flex-wrap:wrap}.count{margin-left:auto;color:#254865}
small,.muted{color:#64798b;font-size:13px}.legend{font-size:13px;color:#526678;margin-top:18px}
.legend span{display:flex;align-items:center;gap:6px}.legend i,.legend b{height:10px;width:14px;border-radius:2px}
.scroll{overflow-x:auto}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;margin-top:14px;white-space:nowrap}
td,th{padding:12px 10px;border-top:1px solid #e5ecf1;text-align:right;font-size:14px}
th:first-child{text-align:left}thead th{font-size:13px;color:#587184;font-weight:550}
thead th:nth-child(2){text-align:center}td[colspan]{text-align:left}tr.ours{background:#eef9f6}
td:last-child span.warn{display:inline-block;max-width:170px;white-space:normal}
.track{display:flex;height:13px;min-width:150px;border-radius:3px;overflow:hidden;background:#e9eff4}
i{background:#e0a446}b{background:#426c97}.ours b,.legend .own{background:#0b8072}
.warn{color:#aa4b25;font-weight:650}.ok{color:#087261;font-weight:650}
details{margin-top:18px;border-top:1px solid #e5ecf1;padding-top:14px}summary{font-weight:650;cursor:pointer}
details p{font-size:13px}
aside{margin:12px 0 28px;border-left:3px solid #87a2b7;padding-left:15px;color:#53697c;font-size:14px}
footer{font-size:13px;color:#63778a}a{color:#195d78;margin-right:15px;text-underline-offset:3px}
@media(max-width:700px){main{padding:22px 10px}section{padding:16px 10px}.count{margin-left:0}small{overflow-wrap:anywhere}}
@media print{body{background:white}main{padding:0}td,th{font-size:10px;padding:6px 4px}.track{min-width:70px}*{print-color-adjust:exact}}
"""


def render(summary: list[Row], pairs: list[Row], files: list[Row], candidates: list[Row] | None = None,
           repeat: tuple[list[Row], list[Row], list[Row]] | None = None) -> str:
    panels = []
    link = '<a href="candidate_pairs.csv">候选双对照</a>' if candidates else ""
    for n in sorted({128, 64, *(int(r["concurrency"]) for r in summary)}, reverse=True):
        rows = [r for r in summary if int(r["concurrency"]) == n]
        designs = {r["design_key"]: (r["initial"] != "ready", r.get("dispatch") != "overlap-v1") for r in rows}
        for design in sorted(designs, key=lambda k: (designs[k], k)) or [""]:
            group = [r for r in rows if r["design_key"] == design]
            original = wave(n, design, group, pairs, candidates or [])
            if repeat and repeat[0] and repeat[0][0]["design_key"] == design:
                controls, refs, checks = repeat
                if {r["design_key"] for r in controls} != {design} or {r["policy"] for r in controls} != set(POLICIES):
                    raise ValueError("Mixed or incomplete control repeat")
                current = controls + [r for r in group if r["policy"] not in POLICIES]
                panels.append('<aside>128 会话的四个对照各测两次。首批与 CPU 补测有时间重叠。'
                              '下表采用 CPU 补测结束后反序复测的四个对照，候选各测一次，两表共用。'
                              '<a href="reverse_controls.csv">复测记录</a> · '
                              '<a href="reverse_candidates.csv">复测配对</a></aside>')
                panels.append(wave(n, design, current, refs, checks))
                panels.append('<details><summary>查看 128 会话首批对照及相同候选</summary>' + original + '</details>')
            else:
                panels.append(original)
    return f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1">
    <title>P3 · 高并发缓存恢复对照</title><style>{CSS}</style><main>
    <div class="eyebrow">P3b　/　SGLang × HiCache　/　单卡单波</div>
    <h1>从应返回到首个 token，整包等了多久？</h1>
    <p>每个会话恢复一次，累计所有会话的耗时。横条越短越好，各组独立定标。
    Copilot 调用间隔驱动构造的私有前缀，预热后同步挂起、错峰返回。会话数是受控负载，不能推断生产并发。</p>
    <div class="legend"><span><i></i>等候客户端提交</span><span><b></b>提交至首个 token</span>
    <span><b class="own"></b>Ours 提交至首个 token</span>两段之和为累计秒数</div>
    {''.join(panels)}
    <aside>多缺页栏给出至少两个会话同时缺页的次数与总次数之比。Native 只观测，不调用外部规划器。
    各策略的观测时机可能不同。控制错误与驻留查询暂不可用的响应数分别列出。
    P1 复核按登记路径和源码哈希匹配规划器，对每个快照重算顺序、保留页数和读延迟。未核验的波次仅作历史参考。
    配对核对预热、输入输出长度、公共前缀、缓存池、文件数和输出哈希。出现差异时，耗时差不能单独归因于调度。
    单波计时包含客户端提交和引擎排队，不代表六轮闭环结果。</aside>
    {file_replay(files)}
    <footer>核查口径与原始汇总　<a href="README.md">单波协议</a><a href="summary.csv">单卡数据</a>
    <a href="pairs.csv">配对检查</a>{link}<a href="attempts.csv">运行状态</a>
    <a href="../p3a_scale/README.md">文件协议</a><a href="../{FILES.relative_to(HERE.parent).as_posix()}">文件数据</a>
    </footer></main></html>"""


if __name__ == "__main__":
    page = render(read(HERE / "summary.csv"), read(HERE / "pairs.csv"), read(FILES),
                  read(HERE / "candidate_pairs.csv"),
                  (read(HERE / "reverse_controls.csv"), read(HERE / "reverse_pairs.csv"),
                   read(HERE / "reverse_candidates.csv")))
    (HERE / "index.html").write_text(page, encoding="utf-8")

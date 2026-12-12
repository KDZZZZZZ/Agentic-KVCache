"""Build the six standalone figures, captioned report and screen previews."""

import fitz

import cases
import cost
import exact
import gain
import head_to_head
import overview
from catalog import BASES, CANDIDATES, HERE, PLOTS, SOURCES
from metrics import BEST, MDD, results, snapshot_stats, write
from style import GRID, INK, SUB, TEAL, W, Panel

PREVIEW = HERE / "preview"


def captions():
    o = results()
    w3 = "Return-W3"
    guide = "Return-Guide"
    if any(min(BASES, key=lambda b: o.total[b][s]) != MDD for s in SOURCES):
        raise ValueError("Update reference method")
    below = sum(all(o.total[m][s] < o.total[MDD][s] for s in SOURCES) for m in CANDIDATES)
    n = len(o.active)
    w, _, loss = o.pair(w3, MDD)
    jit = "Return-Guide + JIT0"
    leaders = [m for m in CANDIDATES if o.pair(m, MDD)[0] >= w]
    assert set(leaders) == {guide, w3, jit} and all(o.pair(m, MDD) == (w, 0, loss) for m in leaders)
    assert o.pair(guide, BEST)[0] == o.pair(jit, BEST)[0]
    strict = [k for k in o.active if all(o.j[m][k] > o.j[BEST][k] for m in CANDIDATES)]
    fi_strict = [k for k in strict if k[0] == "FreeInference"]
    concentrated = sum(o.meta[k][1:3] == (16, 1.0) for k in fi_strict)
    p99_wins, p99_ties, p99_losses = o.pair(w3, MDD, "p99_us")
    assert not p99_ties
    scores = snapshot_stats()
    winner = max(scores, key=lambda m: scores[m]["hits"])
    best_fi = max(CANDIDATES, key=lambda m: o.gain[m]["FreeInference"])
    assert best_fi == w3
    ranges = {
        s: max(o.gain[m][s] for m in CANDIDATES) - min(o.gain[m][s] for m in CANDIDATES)
        for s in SOURCES
    }
    assert max(ranges, key=ranges.get) == "FreeInference"
    return [
        (
            overview,
            "累计等待总览",
            f"{len(CANDIDATES)} 个自由排序版本中，{below} 个在三个来源上的累计等待都低于 MDD-Base",
            "MDD-Base 在三个来源上都是累计等待最低的外部基线。每列单独以它为参照，右侧列出各方法的累计等待秒数。",
            f"每种方法回放同一组 {len(o.keys)} 个条件。各来源的负载和条件数量不同，适合在同一列内比较。小于 1 倍表示优于 MDD-Base。",
            "外部基线包含 LRU、MDD-Base 和 7 种论文策略适配。紫色标出机制与归档对照，金色标出 5 个探索组合。",
        ),
        (
            gain,
            "自由排序版本",
            f"FreeInference 上的差异最大，{w3} 将累计等待降低了 {o.gain[w3]['FreeInference']:.2f}%",
            f"同一版本在 LMCache 上降低 {o.gain[w3]['LMCache']:.2f}%，在 TraceLab 上降低 {o.gain[w3]['TraceLab']:.2f}%。各版本在 TraceLab 上的降幅很接近。",
            "降幅等于 MDD-Base 与该版本的累计等待之差，除以 MDD-Base 的累计等待。条形越往右，降幅越大。",
            "绿色粗体标出按原始微秒值计算的最佳降幅。显示值保留两位小数，四舍五入后相同的数值可能有细微差别。",
        ),
        (
            head_to_head,
            "与每个基线逐一比较",
            f"对 MDD-Base，{len(leaders)} 个版本并列第一，均为 {w} 胜、{loss} 负",
            f"若每个条件都选最优外部基线，{guide} 和探索版 {jit} 各赢 {o.pair(guide, BEST)[0]} 次，{w3} 赢 {o.pair(w3, BEST)[0]} 次。",
            f"只看 {n} 个有等待的条件，其余 {o.zero} 个条件全部方法均为零等待。总等待更少者胜，平局数等于 {n} 减去胜负场次之和。",
            "倒数第二列逐条件取 9 个外部基线的最小值，最后一列固定采用 MDD 排序和精确驻留。颜色按胜场减负场划分。",
        ),
        (
            cases,
            "逐条件比较",
            f"有 {len(strict)} 个条件下，全部自由排序版本都输给了该条件的最优基线",
            f"其中 {len(fi_strict)} 个来自 FreeInference，有 {concentrated} 个集中在并发数为 16、容量为 1 倍的配置。整列橙色叉号表示所有版本都输给了该列的最优基线。",
            "每列固定来源、测试集、并发、容量和读速。绿色圆点表示累计等待低于该列的全部外部基线，短横线表示与最优基线打平。",
            f"容量和读速均相对各来源的参考配置。这里保留 {n} 个有等待条件，另有 {o.zero} 个条件全部方法都为零等待。",
        ),
        (
            cost,
            "规划耗时与尾延迟",
            f"{w3} 的总等待赢了 {w} 次，P99 只赢了 {p99_wins} 次",
            f"与 MDD-Base 相比，{w3} 在 {p99_losses} 个条件下的 P99 更高。它每次规划平均耗时 {o.plan[w3]:.2f} 毫秒，原版 Ours 为 {o.plan['Ours']:.2f} 毫秒。",
            f"左图用 {len(o.keys)} 个条件的规划总耗时除以调用总数。右侧两图在相同的 {n} 个有等待条件上分别比较总等待和条件内的第 99 百分位等待。",
            "规划耗时取本机并行回放中的墙钟值，未覆盖全部执行与驱逐操作，也未计入模拟等待。该计时仅供估计规划开销。",
        ),
        (
            exact,
            "小规模精确解对照",
            f"{winner} 在 900 个静态样例中有 {scores[winner]['hits']} 次达到全局最优",
            f"{w3} 命中 {scores[w3]['hits']} 次，{guide} 命中 {scores[guide]['hits']} 次，原版 Ours 命中 {scores['Ours']['hits']} 次。静态最优命中率与闭环等待的排名有所不同。",
            "每个样例含 5 或 6 个请求。以穷举最优值为参照，左图统计有序等待与最优值相等的次数，右图累计各样例多出的等待，采用对数轴。",
            "只比较能直接给出静态排序及驻留方案的 23 种方法。动态基线不参与，两个 JIT0 组合与原排序相同，未重复绘制。",
        ),
    ]


def build():
    results().output()
    write("exact.csv", list(snapshot_stats().values()))
    PREVIEW.mkdir(exist_ok=True)
    doc = fitz.open()
    tex = ["% Use with graphicx and Chinese typesetting support. Paths start at the project root."]
    toc = []
    items = captions()
    for i, (module, section, title, sub, foot1, foot2) in enumerate(items, 1):
        slug = module.draw()
        with fitz.open(PLOTS / f"{slug}.pdf") as figure:
            h = figure[0].rect.height
            p = Panel(h + 175, W + 52)
            p.text(33, 26, f"KV CACHE    /    {i:02d}", 10, TEAL, True)
            p.text(134, 26, section, 10.5, TEAL, True)
            p.right(
                W + 19, 26, "CPU 配对回放" if module != exact else "静态快照  /  fresh900", 10.5, SUB
            )
            p.text(33, 55, title, 21, INK, True, limit=W - 14)
            p.text(33, 84, sub, 11.5, SUB, limit=W - 14)
            p.line(33, 102, W + 19, 102, GRID, 1)
            p.line(33, h + 119, W + 19, h + 119, GRID, 1)
            p.text(33, h + 135, foot1, 10.5, SUB, limit=W - 14)
            p.text(33, h + 153, foot2, 10.5, SUB, limit=W - 14)
            with fitz.open(stream=p.pdf(), filetype="pdf") as shell:
                doc.insert_pdf(shell)
            page = doc[-1]
            page.show_pdf_page(fitz.Rect(26, 109, 26 + W, 109 + h), figure, 0)
            toc.append([1, section, i])
            caption = (title + "。" + sub + " " + foot1 + " " + foot2).replace("%", r"\%")
            tex.append(
                r"\begin{figure*}[tbp]"
                + "\n"
                + r"  \centering"
                + "\n"
                + r"  \includegraphics[width=\textwidth]{figures/comparison/plots/"
                + slug
                + ".pdf}\n"
                + r"  \caption{"
                + caption
                + "}\n"
                + r"  \label{fig:kv-"
                + slug.replace("_", "-")
                + "}\n"
                + r"\end{figure*}"
            )
    doc.set_toc(toc)
    doc.set_metadata(dict(title="KV Cache 恢复调度算法对比", subject="CPU 配对回放及静态排序对照"))
    pdf = HERE / "comparison.pdf"
    doc.save(pdf, garbage=4, deflate=True)
    doc.close()
    (HERE / "latex_includes.tex").write_text("\n\n".join(tex) + "\n", encoding="utf8")
    with fitz.open(pdf) as check:
        for page, (module, *_) in zip(check, items, strict=True):
            assert not page.get_images() and len(page.get_text()) > 300
            page.get_pixmap(matrix=fitz.Matrix(1.65, 1.65)).save(str(PREVIEW / f"{module.SLUG}.png"))
            print(module.SLUG, round(page.rect.width), round(page.rect.height))


if __name__ == "__main__":
    build()

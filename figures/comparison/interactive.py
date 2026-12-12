"""Build a self-contained comparison reader from the aligned replay table."""

import csv
import json
from pathlib import Path

from catalog import ALL, DATA, GROUP, GROUPS, LABEL, SOURCES

OUTPUT = Path(__file__).with_name("compare.html")


def encode(rows, methods=ALL):
    """Pack the original per-condition measurements, retaining integer wait times."""
    grouped = {}
    for r in rows:
        key = (
            r["dataset"],
            r["pack"],
            int(r["concurrency"]),
            float(r["capacity_multiple"]),
            float(r["speed_multiple"]),
        )
        part = grouped.setdefault(key, {})
        method = r["method"]
        if method in part:
            raise ValueError(f"Duplicate row for {method}, {key}")
        part[method] = [
            int(r["J_us"]),
            int(r["p99_us"]),
            int(r["read_pages"]),
            float(r["plan_cpu_ms"]),
            int(r["replans"]),
        ]
    cases = []
    for key, values in sorted(grouped.items()):
        if set(values) != set(methods) or key[0] not in SOURCES:
            raise ValueError(f"Unexpected or incomplete condition {key}")
        cases.append(
            dict(
                src=key[0],
                pack=key[1],
                n=key[2],
                cap=key[3],
                speed=key[4],
                active=any(v[0] for v in values.values()),
                v=values,
            )
        )
    if {r["src"] for r in cases} != set(SOURCES):
        raise ValueError("Missing data source")
    return dict(sources=SOURCES, methods=methods, labels=LABEL, group=GROUP, groups=GROUPS, cases=cases)


def render(payload):
    data = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    return DOCUMENT.replace("__PAYLOAD__", data)


DOCUMENT = r"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="light">
<title>KV 缓存调度 · 算法对比</title>
<style>
:root{--ink:#132f3f;--muted:#506777;--line:#d9e2e5;--sea:#087f77;--rust:#b95122;--mist:#edf3f4;--soft:#f6f9fa}
*{box-sizing:border-box}body{margin:0;background:#fff;color:var(--ink);font:14px/1.52 "Segoe UI","Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1380px;margin:auto;padding:30px 4% 42px}h1,h2,p{margin:0}h1{font-size:clamp(24px,2.5vw,34px);font-weight:680;letter-spacing:-.5px}
h2{font-size:20px}small,.small,.note,footer{color:var(--muted);font-size:13px}button,input,select{font:inherit;color:inherit}
button,select{cursor:pointer}button,select,input[type=search]{background:white;border:1px solid var(--line);padding:8px 11px;border-radius:7px}
button:hover,select:hover{border-color:#83a5ad}button:focus-visible,input:focus-visible,select:focus-visible{outline:3px solid #6ac9bd;outline-offset:2px}
main>header,.split,.legend,.switch,.field,.tools,.numbers,.tabs,.controls{display:flex;align-items:center;gap:10px;flex-wrap:wrap}
main>header,.split{justify-content:space-between}main>header{padding-bottom:18px;border-bottom:1px solid var(--ink)}
.eyebrow{letter-spacing:1.5px;font:bold 12px/1.7 "Segoe UI",sans-serif;color:var(--sea);margin-bottom:4px}
#size{font-size:14px;color:var(--muted);text-align:right}#size strong{color:var(--ink);font-size:17px}
.controls{margin:18px 0 12px;gap:10px;align-items:end}.field{min-width:0;flex:1;display:grid;gap:5px}.field span{color:var(--muted);font-size:13px}
.field select{height:42px;width:100%;min-width:0;font-size:15px;font-weight:600}
#swap{height:42px;font-size:19px;line-height:1}.tools{margin-bottom:20px;font-size:13px;gap:7px}.tools button{padding:4px 9px;color:var(--muted)}
.tools button[aria-pressed=true]{border-color:var(--sea);color:#05685f;background:#edf8f6}
.cards{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:14px}
.card{padding:17px;border:1px solid var(--line);border-radius:11px;min-width:0}
.card h2{font-size:17px}.numbers{justify-content:space-between;margin:9px 0 13px;gap:6px;align-items:baseline}
.total{font:650 clamp(23px,2.3vw,32px)/1.25 "Segoe UI",sans-serif;letter-spacing:-.65px}.total small{font-size:14px;font-weight:400}
.good{color:var(--sea)}.bad{color:var(--rust)}.neutral{color:var(--muted)}.g{background:var(--sea)}.b{background:var(--rust)}.t{background:#cedadd}
.pair{display:grid;grid-template-columns:38px 1fr auto;gap:10px;align-items:center;margin:5px 0}
.track{height:9px;background:var(--mist);border-radius:2px;overflow:hidden}.track i,.stack i{display:block;height:100%}
.pair .number{text-align:right;min-width:78px}.ref{background:#758b98}.stack{display:flex;overflow:hidden;height:9px;border-radius:2px;background:var(--mist)}
.wtl{padding-top:13px;margin-top:13px;border-top:1px solid var(--line)}.wtl .stack{margin-top:6px}.wtl .split{font-size:13px;gap:5px}
.note{margin:11px 0 20px}.tabs{gap:20px;border-bottom:1px solid var(--line);margin:23px 0 13px}
.tabs button{font-size:17px;border:0;border-bottom:3px solid transparent;background:none;border-radius:0;padding:8px 0;color:var(--muted)}
.tabs button[aria-pressed=true]{font-weight:700;border-color:var(--sea);color:var(--ink)}
.filters{margin:10px 0;gap:8px}.filters .switch{gap:8px}.filters select,.filters input{font-size:13px;height:36px}
.filters input[type=search]{width:165px}.filters label{display:inline-flex;align-items:center;gap:5px;font-size:13px}
input[type=checkbox]{accent-color:var(--sea);height:auto}
.legend{gap:14px;margin:12px 0 8px;color:var(--muted);font-size:13px}
.legend i{display:inline-block;width:9px;height:9px;border-radius:2px;margin-right:5px}
.scroller{overflow:auto;border:1px solid var(--line);border-radius:8px;max-height:72vh;max-height:72dvh}
table{width:100%;border-collapse:separate;border-spacing:0;white-space:nowrap;table-layout:fixed;font-size:13px;min-width:933px}
td,th{padding:8px 11px;border-bottom:1px solid #e6edef;text-align:right;background:white}
tr:last-child td{border-bottom:0}th{font-weight:600;letter-spacing:.1px;color:var(--muted);background:var(--soft);position:sticky;top:0;z-index:2}
th:first-child,td:first-child{position:sticky;left:0;text-align:left;width:200px;z-index:1;box-shadow:1px 0 #e0e8ea}th:first-child{z-index:3}
th .sub{display:block;font-size:11px;font-weight:400}td+td,th+th{border-left:1px solid #e9eeef}
#overview td:first-child button{border:none;background:transparent;text-align:left;padding:0;font-weight:600}
#overview td:first-child small{display:block;font-size:11px}.selected td{background:#edf8f6}.chosen td:first-child{box-shadow:inset 3px 0 #738b9c,1px 0 #e0e8ea}
#overview tr:hover td{background:#f1f6f7}.selected td:first-child button{color:#006a62}
.impact{display:grid;grid-template-columns:1fr 1fr;gap:7px;align-items:center}.impact b{font-weight:600}
.delta{position:relative;height:7px;background:linear-gradient(to right,#f2f5f6 49.7%,#8b9da5 49.7%,#8b9da5 50.3%,#f2f5f6 50.3%);margin-top:5px}
.delta i{position:absolute;top:0;height:100%;border-radius:1px}.cells td:first-child span{font-size:12px;color:var(--muted)}
.cells th:first-child,.cells td:first-child{width:276px}.cells td:last-child{white-space:normal}.cells th:last-child{width:30%}
.cells{min-width:845px}.cells td:last-child .delta{margin-top:1px;height:10px}.cells td{padding:9px 11px}.cells th:last-child{text-align:center}
.hidden,[hidden]{display:none!important}footer{margin-top:24px;padding-top:15px;border-top:1px solid var(--line);line-height:1.8}
#clear{font-size:13px;padding:7px 11px}#reset{margin-left:auto}.amount{font-weight:600;font-size:15px}
@media(max-width:900px){main{padding:21px 16px}.cards{gap:8px}.card{padding:12px}.field select{font-size:13px}
.card .split{gap:3px}.card .split small{font-size:12px}.pair{gap:4px}.pair .number{min-width:69px}.numbers{display:block}.amount{display:block;font-size:13px;margin-top:5px}}
@media(max-width:730px){.cards{grid-template-columns:1fr}.numbers{display:flex;margin:4px 0 8px}
.controls{display:grid;grid-template-columns:minmax(0,1fr) 43px}.field{grid-column:1}.controls #swap{grid-area:1/2/3/3;align-self:center}.wtl{padding-top:8px;margin-top:8px}
.pair{grid-template-columns:38px 1fr 85px}.scroller{max-height:66vh}#size{text-align:left}.tabs{gap:14px}.tabs button{font-size:15px}
table{min-width:860px}.cells th:first-child,.cells td:first-child{width:180px;white-space:normal}.cells{min-width:700px}
th:first-child,td:first-child{width:173px;padding-left:8px}.filters .switch{gap:6px}#reset{margin-left:0}.tools button{font-size:12px}}
</style></head><body>
<main>
<header><div><div class="eyebrow">KV CACHE &nbsp; / &nbsp; CPU 闭环回放</div><h1>恢复调度算法对比</h1></div><div id="size"></div></header>
<div class="controls">
<label class="field"><span>对比方法</span><select id="method"></select></label>
<button id="swap" title="交换两种方法" aria-label="交换两种方法">⇄</button>
<label class="field"><span>参考方法</span><select id="base"></select></label>
</div>
<div class="tools" id="quick"><span class="small">快速选择</span><button id="reset">恢复默认</button></div>
<div class="cards" id="cards" aria-live="polite"></div>
<p class="note" id="rule"></p>
<nav class="tabs" aria-label="对比视图">
<button data-tab="sum" aria-pressed="true">总等待</button>
<button data-tab="win" aria-pressed="false">逐条件胜负</button>
<button data-tab="detail" aria-pressed="false">两方法明细</button>
</nav>
<div class="split filters">
<div class="switch">
<label>来源<select id="source"></select></label>
<label class="listmode">排序<select id="order"></select></label>
<label class="detailmode" hidden>指标<select id="metric"></select></label>
<label class="detailmode" hidden>排序<select id="rank"><option value="loss">退步最大</option><option value="gain">改善最大</option><option value="natural">按条件</option></select></label>
</div>
<div class="switch listmode">
<select id="kind" aria-label="算法分组"></select><input type="search" id="filter" placeholder="查找算法" aria-label="查找算法">
</div>
<label class="detailmode" hidden><input type="checkbox" id="active" checked>隐藏共同零等待条件</label>
</div>
<div id="legend" class="legend"></div>
<div class="scroller" id="frame" tabindex="0" role="region" aria-label="算法对比图，可横向滚动">
<table id="overview"></table>
</div>
<p id="explain" class="note"></p>
<footer>统一执行器采用单读取通道、16 页批量和软驻留。各外部策略按仓库中的适配实现运行。相同来源的资源扫描会复用会话，条件数不代表独立样本数。<br>
累计等待按来源单独计算，越低越好。规划耗时单独计量，未计入模拟等待。探索组合用于诊断，尚未独立验证。</footer>
</main>
<script id="data" type="application/json">__PAYLOAD__</script>
<script>
'use strict';
const $=id=>document.getElementById(id);
const {cases,methods,labels,groups,group,sources}=JSON.parse($('data').textContent);
const sub=Object.fromEntries(sources.map(x=>[x,cases.filter(c=>c.src===x)]));
const active=cases.filter(c=>c.active);
const title=m=>labels[m]+(group[m]===groups[3]?'（探索）':'');
const opts=arr=>arr.map(([v,d])=>`<option value="${v}">${d}</option>`).join('');
const choices=groups.map(g=>`<optgroup label="${g}">${opts(methods.filter(m=>group[m]===g).map(m=>[m,title(m)]))}</optgroup>`).join('');
$('method').innerHTML=$('base').innerHTML=choices;
$('source').innerHTML=opts([['all','全部来源'],...sources.map(x=>[x,x])]);
$('kind').innerHTML=opts([['all','全部分组'],...groups.map(g=>[g,g])]);
const modes=[['总等待','秒',1e6],['P99 等待','秒',1e6],['读取量','页',1],['单次规划均值','毫秒',1]];
$('metric').innerHTML=opts(modes.map(([m],i)=>[i,m]));
$('size').innerHTML=`<strong>${methods.length}</strong> 种方法　<strong>${cases.length}</strong> 个条件<br>${cases.length-active.length} 个共同零等待　${active.length} 个有等待`;
const quick=['Ours','Return-2','Return-Guide','Return-W3','Return-2 / Linear','HotBeam-W3'].filter(m=>methods.includes(m));
for(const m of quick){
 const b=document.createElement('button');b.textContent=title(m);b.dataset.method=m;b.onclick=()=>choose(m);$('quick').insertBefore(b,$('reset'));
}
const totals=Object.fromEntries(methods.map(m=>[m,Object.fromEntries(sources.map(s=>[s,sub[s].reduce((a,c)=>a+c.v[m][0],0)]))]));
const fmt=(n,d=3)=>n.toLocaleString('en-US',{minimumFractionDigits:d,maximumFractionDigits:d});
const sec=n=>fmt(n/1e6);
const cls=v=>v>0?'good':v<0?'bad':'neutral';
const sig=v=>v>0?'+':v<0?'−':'';
const percent=(x,y)=>!y?(x?'无分母':'持平'):x===y?'0.00%':sig(y-x)+(Math.abs((y-x)/y)<.00005?'&lt;0.01':fmt(Math.abs((y-x)*100/y),2))+'%';
const val=(c,m,j)=>j===3?c.v[m][3]/c.v[m][4]:c.v[m][j];
const count=(arr,m,b)=>{let v=[0,0,0];for(const c of arr){v[1+Math.sign(c.v[m][0]-c.v[b][0])]++}return v};
const stack=v=>`<div class="stack" aria-hidden="true">${v.map((n,i)=>`<i class="${['g','t','b'][i]}" style="width:${100*n/(v[0]+v[1]+v[2]||1)}%"></i>`).join('')}</div>`;
const bar=(v,w)=>`<div class="delta"><i class="${v<0?'b':'g'}" style="width:${50*Math.min(1,Math.abs(v)/(w||1))}%;${v<0?'right':'left'}:50%"></i></div>`;
let tab='sum', m,b;
function choose(next){$('method').value=next;redraw()}
function cards(){
 $('cards').innerHTML=sources.map(s=>{
  const a=totals[m][s],r=totals[b][s],v=count(sub[s].filter(c=>c.active),m,b);
  const pair=(k,z,c)=>`<div class="pair"><small>${k}</small><div class="track"><i class="${c}" style="width:${100*z/(Math.max(a,r)||1)}%"></i></div><span class="number">${sec(z)}</span></div>`;
  return `<section class="card"><div class="split"><h2>${s}</h2><small>${sub[s].length} 个条件</small></div>
   <div class="numbers"><span class="total">${sec(a)} <small>秒</small></span><span class="amount ${cls(r-a)}">${a===r?'总等待持平':'降幅 '+percent(a,r)}</span></div>
   ${pair('对比',a,a>r?'b':'g')}${pair('参考',r,'ref')}
   <div class="wtl"><div class="split"><small>有等待的 ${v[0]+v[1]+v[2]} 组</small>
   <span><b class="good">${v[0]} 胜</b>　${v[1]} 平　<b class="bad">${v[2]} 负</b></span></div>${stack(v)}</div></section>`;
 }).join('');
 const [w,t,l]=count(active,m,b);
 $('rule').textContent=`${title(m)} 对 ${title(b)}　共 ${w} 胜、${t} 平、${l} 负。胜负按每组总等待判定，只统计至少一种方法有等待的条件。各来源分别累计等待，图中横条独立缩放。`;
}
const shown=()=>sources.filter(s=>$('source').value==='all'||s===$('source').value);
function setOrder(){
 const current=$('order').value;
 $('order').innerHTML=opts([['all','按分组'],...shown().map(s=>[s,s+' 等待从低到高'])]);
 if(shown().includes(current)) $('order').value=current;
 else if(shown().length===1) $('order').value=shown()[0];
}
function table(head,rows){
 $('overview').innerHTML='<thead><tr>'+head.map(x=>'<th scope="col">'+x+'</th>').join('')+'</tr></thead><tbody>'+
   (rows.join('')||`<tr><td colspan="${head.length}">没有符合筛选的记录</td></tr>`)+'</tbody>';
}
function grid(){
 const all=shown(),sort=$('order').value,filter=$('filter').value.trim().toLowerCase(),kind=$('kind').value;
 const list=methods.filter(k=>(kind==='all'||kind===group[k])&&title(k).toLowerCase().includes(filter));
 if(sort!=='all') list.sort((i,j)=>totals[i][sort]-totals[j][sort]);
 const isSum=tab==='sum';
 const head=[`方法 · ${list.length} 种<span class="sub">点击名称进行对比</span>`,
   ...all.map(s=>`${s}<span class="sub">${isSum?'总等待（秒）　/　降幅':'胜　/　平　/　负'}</span>`)];
 $('legend').innerHTML=`<strong>参考　${title(b)}</strong>`+(isSum
  ?'<span><i class="g"></i>向右为改善</span><span><i class="b"></i>向左为退步</span><span>横条范围 ±25%，超出时以数值为准</span>'
  :'<span><i class="g"></i>胜</span><span><i class="t"></i>平</span><span><i class="b"></i>负</span><span>共同零等待条件已排除</span>');
 const rows=list.map(k=>{
  const cell=s=>{
   if(!isSum){
    const v=count(sub[s].filter(c=>c.active),k,b);
    return `<td>${v.join('　/　')}${stack(v)}</td>`;
   }
   const x=totals[k][s],y=totals[b][s];
   return `<td><div class="impact"><span>${sec(x)}</span><b class="${cls(y-x)}">${percent(x,y)}</b></div>${bar(y?100*(y-x)/y:0,25)}</td>`;
  };
  return `<tr class="${k===m?'selected':''} ${k===b?'chosen':''}">
    <td><button data-pick="${k}">${labels[k]}</button><small>${group[k]}${k===b?' · 参考':''}${k===m?' · 对比':''}</small></td>
    ${all.map(cell).join('')}</tr>`;
 });
 $('overview').style.minWidth=all.length===1?'390px':'';
 table(head,rows);
 $('explain').textContent=isSum?'降幅 =（参考总等待 − 该方法总等待）÷ 参考总等待。各来源分别汇总，按原始微秒值计算。':'对每组条件比较两种方法的总等待，较低者胜。选择某来源的等待排序可按该来源的累计等待从低到高查看。';
}
function detail(){
 const j=Number($('metric').value), [name,unit,scale]=modes[j],rank=$('rank').value;
 const arr=cases.filter(c=>shown().includes(c.src)&&(!$('active').checked||c.active));
 const diff=c=>val(c,b,j)-val(c,m,j);
 if(rank!=='natural') arr.sort((i,k)=>(diff(i)-diff(k))*(rank==='loss'?1:-1));
 const end=Math.max(0,...arr.map(c=>Math.abs(diff(c))));
 const show=x=>fmt(x/scale,[6,6,0,5][j]);
 $('legend').innerHTML=`<strong>${arr.length} 个条件 · ${name}（${unit}）</strong><span>对比　${title(m)}</span><span>参考　${title(b)}</span>`;
 $('overview').style.minWidth='';
 const rows=arr.map(c=>{
  const d=diff(c);
  return `<tr><td><b>${c.src} · ${c.pack}</b><br><span>并发 ${c.n}　容量 ${c.cap}×　速度 ${c.speed}×</span></td>
   <td>${show(val(c,m,j))}</td><td>${show(val(c,b,j))}</td><td class="${cls(d)}">${sig(d)}${show(Math.abs(d))}</td>
   <td>${bar(d,end)}</td></tr>`;
 });
 table(['回放条件','对比','参考','参考 − 对比','退步　←　0　→　改善'],rows);
 $('explain').textContent='每行比较相同条件。横条按当前最大绝对差缩放，向右表示改善。共同零等待仅按总等待判定。'+(j===3?'单次规划均值为该条件下规划函数的墙钟总耗时除以重规划次数。计时受并行负载影响，未覆盖全部驱逐和执行操作。':'');
}
function redraw(){
 m=$('method').value;b=$('base').value;
 document.querySelectorAll('[data-method]').forEach(el=>el.setAttribute('aria-pressed',el.dataset.method===m));
 document.querySelectorAll('[data-tab]').forEach(el=>el.setAttribute('aria-pressed',el.dataset.tab===tab));
 document.querySelectorAll('.listmode').forEach(el=>el.hidden=tab==='detail');
 document.querySelectorAll('.detailmode').forEach(el=>el.hidden=tab!=='detail');
 $('overview').className=tab==='detail'?'cells':'';
 cards();if(tab==='detail') detail();else grid();
}
function reset(){
 tab='sum';$('method').value=methods.includes('Return-Guide')?'Return-Guide':methods[0];
 $('base').value=methods.includes('MDD-Base')?'MDD-Base':methods[1];
 $('source').value=$('kind').value='all';$('metric').value='0';$('filter').value='';
 $('rank').value='loss';$('active').checked=true;setOrder();$('order').value='all';
 $('frame').scrollTo(0,0);redraw();
}
$('swap').onclick=()=>{$('base').value=m;choose(b)};
$('reset').onclick=reset;
$('overview').onclick=e=>{const el=e.target.closest('[data-pick]');if(el)choose(el.dataset.pick)};
document.querySelectorAll('[data-tab]').forEach(el=>el.onclick=()=>{tab=el.dataset.tab;$('frame').scrollTo(0,0);redraw()});
document.querySelectorAll('select,input').forEach(el=>el.addEventListener('input',()=>{
 if(el.id==='source')setOrder();$('frame').scrollTo(0,0);redraw();
}));
reset();
</script></body></html>"""


def main():
    with (DATA / "cells.csv").open(encoding="utf8", newline="") as f:
        payload = encode(csv.DictReader(f))
    OUTPUT.write_text(render(payload), encoding="utf8")
    print(f"{OUTPUT}: {len(payload['cases'])} conditions, {len(payload['methods'])} policies")


if __name__ == "__main__":
    main()

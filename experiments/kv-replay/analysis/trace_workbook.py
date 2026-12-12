"""Build the Chinese workbook for the frozen CPU and physical I/O replays."""
from pathlib import Path
import tempfile
import zipfile
import pandas as pd
import xlsxwriter
from openpyxl import load_workbook

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/'analysis'/'tables'
policies = {'E':'本文完整算法 E','D':'仅第一阶段 D','A':'LRU＋按需','MDD':'MDD＋精确驻留','SPT':'SPT＋精确驻留',
            'CacheWise':'CacheWise 适配','Nalar':'Nalar 适配','TripleKV-Oracle':'TripleKV-Oracle 适配',
            'TokenCake':'TokenCake 适配','Continuum':'Continuum 适配','RR-Evict':'RR-Evict 适配','MIA-style':'MIA 适配'}
tiers = {'ample':'宽裕','critical':'临界','tight':'紧张'}
fields = {
    'pack':'会话包','policy':'策略','baseline':'对照策略','tier':'容量档','capacity_pages':'容量（页）',
    'capacity':'容量（页）','concurrency':'并发会话','bw':'带宽倍率','page_us':'模型单页读时（µs）',
    'batch':'最大批量','turn':'轮索引（从 0 起）','stage':'模式','runs':'运行数','sessions':'会话数',
    'recoveries':'恢复数','recoveries_per_rep':'每次运行的恢复数','total_wait_ms':'总等待 J（ms）',
    'mean_ms':'每次恢复均值（ms）','p50_ms':'P50（ms）','p95_ms':'P95（ms）','p99_ms':'P99（ms）','max_ms':'最大等待（ms）',
    'zero_count':'零等待数','zero_pct':'零等待率（%）','over_100ms':'等待超过 100 ms 的恢复数',
    'read_pages':'累计读取页','evicted_pages':'累计驱逐页','peak_pages':'峰值页（含在途预留）','overridden_pages':'覆盖保护页',
    'capacity_refusals':'容量或准入拒绝事件数','replans':'规划次数','plan_ms':'规划累计（ms）',
    'plan_us_per_call':'每次规划平均（µs）','avg_session_completion_s':'平均会话完成（s）',
    'mean_pack_makespan_s':'三个包末次释放的平均时刻（s）','session_rank':'会话序号（从 0 起）','resume_no':'第几次恢复',
    'due_us':'应恢复时刻（µs）','resume_us':'实际恢复时刻（µs）','wait_ms':'额外等待（ms）',
    'J_us':'总等待 J（µs）','mean_us':'平均等待（µs）','p95_us':'P95（µs）','max_us':'最大等待（µs）',
    'zeros':'零等待数','plan_cpu_ms':'规划累计（ms）','makespan_us':'整包末次释放（µs）',
    'sum_jct_us':'各会话末次释放时刻之和（µs）','hint_denials':'预取被拒次数','settings':'配对设置数',
    'E_lower':'E 等待更低','equal':'等待相同','E_higher':'E 等待更高','median_diff_ms':'E 减对照的中位数（ms）',
    'min_diff_ms':'E 减对照的最小值（ms）','max_diff_ms':'E 减对照的最大值（ms）',
    'reps':'重复数','rep':'重复序号（从 0 起）','order':'该轮执行顺序','median_total_wait_ms':'总等待中位数（ms）',
    'min_total_wait_ms':'三次中最低总等待（ms）','max_total_wait_ms':'三次中最高总等待（ms）',
    'median_mean_wait_ms':'每次恢复均值的中位数（ms）','median_p95_wait_ms':'各次 P95 的中位数（ms）',
    'median_max_wait_ms':'各次最大等待的中位数（ms）','median_zero_count':'零等待数中位数',
    'median_read_pages':'读页中位数','median_evicted_pages':'驱逐页中位数','median_peak_pages':'峰值页中位数',
    'median_kernel_read_MiB':'内核读量中位数（MiB）','median_read_service_ms':'文件读取服务时间中位数（ms）',
    'matched_sim_total_wait_ms':'同条件模拟总等待（ms）','matched_sim_read_pages':'同条件模拟读页数',
    'matched_sim_J_us':'同条件模拟总等待（µs）','page_bytes':'单页字节数','allocated_file_bytes':'分配的文件字节',
    'logical_read_bytes':'逻辑读取字节','read_service_us':'文件读取服务时间（µs）','process_read_bytes':'进程内核读取字节',
    'status':'完成状态','pressure':'容量系数','capacity_blocks':'容量（块）','block_us':'假设块读时（µs）',
    'read_blocks':'累计读取块','peak_blocks':'峰值块','evicted_blocks':'累计驱逐块',
    'rank':'包内序号（从 0 起）','sid':'源会话 ID','source_model':'源模型','source_turn':'源会话轮索引',
    'input_tokens':'本轮输入 tokens','prescribed_output':'规定输出 tokens','pre_gap_us':'两轮间隔（µs）',
    'prior_input_lcp':'相邻输入的公共前缀 tokens','prev_tokens':'上一轮输入 tokens','pages':'恢复所需整页',
}

spec = [
    ('12并发CPU','cpu_aggregate','同一带宽下的三档容量。每行合并三个包、36 个会话、216 次恢复。'),
    ('CPU全闭环','cpu_all','108 组配对设置 × 13 种策略。每行是一种策略在一个包、一个资源配置下的六轮闭环。'),
    ('CPU逐次恢复','cpu_waits','12 并发、1× 带宽、三档容量的逐次恢复记录。各组时钟从共同首次挂起起算。'),
    ('主数据配对','cpu_pairs','分别与 E 比较全部 108 个闭环条件。差值为 E 总等待减对照总等待。'),
    ('文件实测分组','disk_aggregate','三个留出包、两档物理 DRAM 容量、十种策略。每个指标分别取三次运行中位数。'),
    ('文件实测单次','disk_all','20 次校准和 180 次留出运行。文件读取时间仅计 HiCacheFile.get，墙钟总等待含驱动与校验。'),
    ('文件逐次恢复','disk_waits','从原始实物 I/O 日志提取。每个快照八次恢复；应恢复和实际恢复均相对于该次实验起点。'),
    ('第二数据集典型点','second_detail','FreeInference 的中间容量 0.90×、中间读时 500 µs/块。每行 216 次恢复。'),
    ('第二数据集配对','second_pairs','FreeInference 上三个包 × 三档容量 × 三种块读时，共 27 组设置。'),
    ('第二数据集全闭环','second_all','351 个闭环结果。读取量和空间单位为 16-token 块；时间列随列名标记。'),
    ('第二数据集逐次恢复','second_waits','中间容量和块读时的逐次恢复记录。每包 12 个会话，六轮恢复。'),
    ('留出轨迹特征','heldout_trace','LMCache 三个留出包共 60 个会话的六次恢复；表中既有工作负载元数据，也有事后核对字段。'),
]
data = {key:pd.read_csv(DATA/f'{key}.csv', keep_default_na=False) for _,key,_ in spec}
outfile = ROOT/'KV_trace_metrics.xlsx'
with tempfile.NamedTemporaryFile(dir=ROOT, prefix='.kv-trace-metrics-',suffix='.xlsx',delete=False) as handle:
    tmp = Path(handle.name)
wb = xlsxwriter.Workbook(str(tmp), {'strings_to_urls':False})
wb.set_properties({'title':'真实 Agent 轨迹的 KV 恢复指标','subject':'真实轨迹闭环与 HiCacheFile 物理 I/O','author':'Codex'})
title = wb.add_format({'font_name':'Microsoft YaHei','bold':True,'font_size':17,'font_color':'#FFFFFF','bg_color':'#153D46','valign':'vcenter'})
sub = wb.add_format({'font_name':'Microsoft YaHei','font_size':10,'font_color':'#26464D','bg_color':'#E5F2F0','valign':'vcenter','text_wrap':True})
head = wb.add_format({'font_name':'Microsoft YaHei','bold':True,'font_color':'#FFFFFF','bg_color':'#24736E','valign':'vcenter','text_wrap':True})
sec = wb.add_format({'font_name':'Microsoft YaHei','bold':True,'font_color':'#145D59','font_size':12,'bottom':1,'bottom_color':'#A6CBC5'})
note = wb.add_format({'font_name':'Microsoft YaHei','font_color':'#293C40','font_size':10,'valign':'vcenter','text_wrap':True})
link = wb.add_format({'font_name':'Microsoft YaHei','font_color':'#15585C','bold':True,'underline':1,'valign':'vcenter'})
num = wb.add_format({'num_format':'#,##0.000;[Red](#,##0.000);0'})
whole = wb.add_format({'num_format':'#,##0;[Red](#,##0);0'})
percentage = wb.add_format({'num_format':'0.0"%"'})

intro = wb.add_worksheet('总览')
intro.hide_gridlines(2); intro.set_zoom(90)
intro.set_column('A:A',20); intro.set_column('B:B',23);intro.set_column('C:F',18)
intro.set_column('G:G',3);intro.set_column('H:P',11)
intro.set_row(0,39);intro.merge_range('A1:P1','真实 Agent 轨迹的 KV 恢复指标',title)
intro.merge_range('A2:P2','LMCache 真实工具往返轨迹、FreeInference 块链和 SGLang HiCacheFile 墙钟回放。GPU 端到端推理完成数为 0。',sub); intro.set_row(1,26)
intro.merge_range('A4:F4','LMCache 闭环　12 并发，1× 校准带宽',sec)
for col,h in enumerate(('容量（页）','策略','总等待（ms）','P95（ms）','零等待数 / 216','读取页数')):
    intro.write(4,col,h,head)
intro.set_row(4,28)
row=5
for tier in ('critical','tight'):
    for name in ('E','D','CacheWise','A'):
        o=data['cpu_aggregate'].query('tier == @tier and policy == @name').iloc[0]
        for col,v in enumerate([int(o.capacity_pages),policies[name],float(o.total_wait_ms),float(o.p95_ms),int(o.zero_count),int(o.read_pages)]):
            intro.write(row,col,v,num if col in (2,3) else whole if col in (0,4,5) else None)
        row+=1
intro.merge_range('A16:F16','物理文件回放　8 并发，每个数为三次运行中位数',sec)
for col,h in enumerate(('测试包','容量（页）','E 总等待（ms）','D 总等待（ms）','CacheWise 总等待（ms）','E 读页数')):
    intro.write(16,col,h,head)
intro.set_row(16,34)
row=17
for tier in ('critical','tight'):
    for pack in ('test1','test2','test3'):
        d=data['disk_aggregate'].query('pack == @pack and tier == @tier').set_index('policy')
        vals=[pack,int(d.loc['E','capacity_pages']),*[float(d.loc[p,'median_total_wait_ms']) for p in ('E','D','CacheWise')],int(d.loc['E','median_read_pages'])]
        for col,v in enumerate(vals):
            intro.write(row,col,v,num if col in (2,3,4) else whole if col in (1,5) else None)
        row+=1
intro.merge_range('A26:P26','指标与复核口径',sec)
notes=[
    ('额外等待','每次等待 = 恢复时刻 − 工具应返回时刻，J 是当前样本的等待之和。输入中的工具间隔按已知量提供。'),
    ('尾部与零等待','P95/P99 将逐次等待由小到大排序，取第 ⌈0.95n⌉ / ⌈0.99n⌉ 项。临界档的 207/216 次零等待使 P95 为 0。实物每次仅八个请求，单次运行 P95 等于该次最大值。'),
    ('时间与存储','CPU 闭环使用虚拟时钟；每个会话的完成时刻从共同首次挂起到最后一轮释放。CPU 页为 64 tokens，物理页为 1,835,008 字节。FreeInference 的 16-token 块使用独立的假设读时。'),
    ('规划开销','规划耗时取原始归档中对 decide 调用的墙钟计时，除以规划次数得到每次均值。闭环虚拟时钟另行推进。各论文策略在逐次驱逐等路径的额外开销未计入该项。'),
    ('占用预测','LMCache 闭环执行时长为 1 ms 加每个规定输出 token 1 ms，规划仅见校准包上的分桶中位数。固定快照和文件回放执行时长与该分桶估计相同。'),
    ('抽样单位','每种资源设置重用三个留出包；每档 12 并发的逐次统计合并 36 个会话。108 个配对设置、同会话六轮以及 I/O 三次重复共享数据。'),
    ('实物读写','页内容为可校验的随机字节。有限 DRAM 槽及 HiCacheFile 实际读取，逐页 SHA-256 核验。内核读量来自 /proc/self/io 的 read_bytes。文件系统为 overlay，底层型号未知。'),
    ('主数据源','LMCache Agentic Traces 的五个分片经 Qwen2.5-1.5B-Instruct 重新分词。冻结清单及原轨迹字段见复现包 frozen/manifest.json 与 frozen/turns.csv。'),
    ('结果来源','CPU 明细取 results/paper_test1.csv 至 paper_test3.csv；物理 I/O 取 results/paper_disk.jsonl、paper_disk_matched.csv；独立数据取 freeinference_paper.csv 和 freeinference_sessions.csv。'),
    ('核验范围','重新回放 LMCache 117 个与 FreeInference 39 个闭环配置，逐项核对归档确定性指标；物理 I/O 全部 200 次运行的逐次等待从原事件提取。'),
]
for ri,(name,description) in enumerate(notes,26):
    intro.write(ri,0,name,head);intro.merge_range(ri,1,ri,15,description,note);intro.set_row(ri,27)
intro.merge_range('A39:P39','工作表目录',sec)
for ri,(sheet,_,subtitle) in enumerate(spec,39):
    intro.write_url(ri,0,f"internal:'{sheet}'!A1",link,sheet)
    intro.merge_range(ri,1,ri,15,subtitle,note); intro.set_row(ri,21)

for sheet, key, subtitle in spec:
    frame=data[key].copy()
    if key in ('cpu_aggregate','second_detail'):
        if 'tier' in frame:
            frame['__t']=frame.tier.map({'critical':0,'tight':1,'ample':2})
        frame['__p']=frame.policy.map({p:i for i,p in enumerate(policies)}).fillna(100)
        temp=[s for s in ('__t','__p') if s in frame]
        frame=frame.sort_values(temp).drop(columns=temp)
    for col in ('policy','baseline'):
        if col in frame:frame[col]=frame[col].replace(policies)
    if 'tier' in frame:frame['tier']=frame.tier.replace(tiers)
    ws=wb.add_worksheet(sheet);ws.hide_gridlines(2);ws.set_zoom(85)
    cols=list(frame.columns);end=len(cols)-1
    ws.set_row(0,35);ws.merge_range(0,0,0,end,sheet,title)
    ws.set_row(1,31);ws.merge_range(1,0,1,end,subtitle,sub);ws.set_row(3,38)
    for c,k in enumerate(cols):
        label=fields[k]
        if key=='second_all':
            label={'read_pages':'累计读取块','evicted_pages':'累计驱逐块','peak_pages':'峰值块','overridden_pages':'覆盖保护块'}.get(k,label)
        ws.write(3,c,label,head)
        width=min(31,max(13,len(label)*1.6+4))
        if k in ('policy','baseline'):width=27
        if k=='sid':width=48
        if k=='source_model':width=24
        fmt=None
        if pd.api.types.is_numeric_dtype(frame[k]):
            fmt=percentage if k=='zero_pct' else num if k.endswith(('_ms','_s')) or k in ('plan_us_per_call','mean_us','bw','pressure','read_service_us','median_kernel_read_MiB') else whole
        ws.set_column(c,c,width,fmt)
    for ri,vals in enumerate(frame.itertuples(index=False,name=None),4):
        ws.write_row(ri,0,vals)
    ws.freeze_panes(4,2);ws.autofilter(3,0,3+len(frame),end)

# Columns C–E in the paired sheet contain lower, equal, higher counts for the same 108 settings.
chart=wb.add_chart({'type':'bar','subtype':'stacked'})
for col,label,color in [(2,'E 等待更低','#007F77'),(3,'相同','#CAD4D5'),(4,'E 等待更高','#B66A43')]:
    chart.add_series({'name':label,'categories':['主数据配对',4,0,15,0],'values':['主数据配对',4,col,15,col],
                      'fill':{'color':color},'border':{'none':True}})
chart.set_title({'name':'LMCache 的 108 个配对闭环条件','name_font':{'size':12}})
chart.set_x_axis({'name':'设置数','min':0,'max':108,'major_unit':27,'minor_gridlines':{'visible':False}})
chart.set_y_axis({'reverse':True,'num_font':{'size':8}})
chart.set_legend({'position':'bottom','font':{'size':9}})
chart.set_chartarea({'border':{'none':True}})
chart.set_size({'width':540,'height':420})
intro.insert_chart('H4',chart)
wb.close()

with zipfile.ZipFile(tmp) as z:
    assert z.testzip() is None
book=load_workbook(tmp,read_only=True,data_only=True)
assert book.sheetnames==['总览',*[s[0] for s in spec]]
for sheet,key,_ in spec:
    assert book[sheet].max_row == len(data[key])+4
assert abs(book['总览']['C6'].value-79.020)<1e-9
assert abs(book['总览']['C18'].value-1.027)<1e-9
book.close()
tmp.replace(outfile)
print(f'{outfile}  {outfile.stat().st_size:,} bytes, {len(spec)+1} verified sheets')

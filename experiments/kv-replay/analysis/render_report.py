from pathlib import Path
import re,subprocess
from weasyprint import HTML
root=Path(__file__).resolve().parents[1] / 'kv_experiments'
body=subprocess.check_output(['pandoc','REPORT.md','--from=gfm','--to=html'],text=True,cwd=root)
body=re.sub(r'<a href="(?!https?://)[^"]+">([^<]+)</a>',r'<span class="reference">\1</span>',body)
for heading in ('小规模 OPT','表 1','表 2','表 3'):
    body=re.sub(r'(<h2)([^>]*>)('+re.escape(heading)+')',r'\1 class="newpage"\2\3',body)
body=body.replace('</h1>', '</h1><p class="meta">配对实验报告　·　可点击的数据与代码索引见同包 REPORT.md</p>',1)
css="""
@page {size:A4; margin:17mm 16mm 17mm; @bottom-left{content:"KV 分页调度实验　/　2026.12.10";font:8pt "Noto Sans CJK SC";color:#62726e}
@bottom-right{content:counter(page) " / " counter(pages);font:8pt "DejaVu Sans";color:#62726e}}
body{font:9.4pt/1.52 "Noto Sans CJK SC",sans-serif;color:#1c302f}
h1{font-size:25pt;line-height:1.2;margin:0 0 4mm;color:#103f43}h2{font-size:15pt;margin:5mm 0 2.5mm;color:#154d50;line-height:1.3;
break-after:avoid}h2.newpage{break-before:page;margin-top:0}.meta{font-size:9pt;color:#53736f;margin-bottom:6mm}
p{margin:2.3mm 0;orphans:2;widows:2} ul{padding-left:5mm;margin:1mm 0}li{margin:1.5mm 0}strong{font-weight:700}
table{border-collapse:collapse;font-size:8.8pt;width:100%;margin:3mm 0;break-inside:avoid}th{background:#dcecea;color:#183f42}
th,td{border-bottom:.4pt solid #c6d4d1;padding:1.15mm 1.15mm;line-height:1.38}td:first-child,th:first-child{text-align:left}
tbody tr:nth-child(2n){background:#f4f7f6}img{max-width:100%;max-height:63mm;display:block;margin:3mm auto}
code{font:8.4pt "DejaVu Sans Mono","Noto Sans CJK SC";overflow-wrap:anywhere}.reference,a{color:#386c6a}
"""
html='<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>KV 分页调度实验结果</title><style>'+css+'</style><body>'+body+'</body></html>'
HTML(string=html,base_url=str(root)+'/').write_pdf(root/'REPORT.pdf')

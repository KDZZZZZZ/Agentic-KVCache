"""Calibration-only tuning sensitivity. The frozen primary comparison stays at its initial settings."""
import itertools
import json
from pathlib import Path
from e1 import write_csv
from e2 import load,calibrate,shape
from simulator import simulate

GRID={'TripleKV-Oracle':[dict(lead_pages=x) for x in (1,0,4,16)],
      'MIA-style':[dict(tau_us=t,beta=b) for t,b in itertools.product((1000000,250000,4000000),(1,.5,0))],
      'TokenCake':[dict(upload_lead=x) for x in (2,1,4)],
      'RR-Evict':[dict(rr_chunk=x) for x in (1,4,16)]}

def run():
    packs=load();caps,u=calibrate(packs['cal'])
    d=json.loads(Path('results/hicache_calibration.json').read_text())['baseline_page_us']
    grid=[];selected={};test=[]
    for name,options in GRID.items():
        seq=shape(packs['cal'][:12],u)
        def assess(opt):
            J=sum(simulate(seq,m,d,name,batch=16,mode='soft',params=opt)['J_us'] for m in caps.values())
            grid.append(dict(policy=name,options=json.dumps(opt),cal_sum_us=J))
            return J
        selected[name]=min(options,key=assess)
    write_csv('results/paper_parameter_cal.csv',grid)
    Path('results/paper_parameters_selected.json').write_text(json.dumps(selected,indent=2))
    for pk in ('test1','test2','test3'):
        for count in (8,12,16,20):
            seq=shape(packs[pk][:count],u)
            for tier,cap in caps.items():
                for bw in (.5,1,2):
                    for name,params in selected.items():
                        r=simulate(seq,cap,round(d/bw),name,batch=16,mode='soft',params=params)
                        test.append(dict(pack=pk,concurrency=count,tier=tier,bw=bw,policy=name,options=json.dumps(params),
                                         J_us=r['J_us'],read_pages=r['read_pages']))
    write_csv('results/paper_tuned_test.csv',test)

if __name__=='__main__':run()

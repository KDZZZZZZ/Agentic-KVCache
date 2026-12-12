"""Select one optional GPU competitor using only the independent calibration split."""
import csv,json
from pathlib import Path

def select():
    names=('CacheWise','TokenCake','Continuum')
    data=list(csv.DictReader(open('results/paper_calibration.csv')))
    cpu={n:sum(int(r['J_us']) for r in data if r['policy']==n and r['stage']=='closed') for n in names}
    io=list(map(json.loads,open('results/paper_disk.jsonl')))
    # Predefined rank sum across independent CPU and real-I/O calibration objectives.
    disk={}
    for n in names:
        rows=[r for r in io if r['pack']=='cal' and r['policy']==n and r['status']=='complete']
        if {r['tier'] for r in rows}!={'critical','tight'}:raise ValueError('Calibration disk groups incomplete')
        disk[n]=sum(r['J_us'] for r in rows)
    rank=lambda scores,n:1+sum(v<scores[n] for v in scores.values())
    scores={n:rank(cpu,n)+rank(disk,n) for n in names}
    selected=min(names,key=lambda n:(scores[n],rank(cpu,n),n))
    result=dict(calibration_pack='cal',cpu_sum_us=cpu,real_io_sum_us=disk,rank_sum=scores,
                rule='sum of within-domain ranks, ties by CPU rank then name',selected=selected)
    Path('results/paper_gpu_selection.json').write_text(json.dumps(result,indent=2))
    return selected

if __name__=='__main__':print(select())

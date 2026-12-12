"""Create standalone research plots and machine-readable paired tables."""
import argparse
import json
import math
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from e2 import load,calibrate,shape,one_snapshot
from page import fixed
from frontier import maximum_page_time
from simulator import simulate

OUT=Path('figures')
OUT.mkdir(exist_ok=True)
POLICY_LABELS={'A':'LRU / demand','D':'Stage 1 only (D)','E':'Full policy (E)'}
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})

def save(fig,name):
    fig.savefig(OUT/(name+'.png'),dpi=175,bbox_inches='tight')
    fig.savefig(OUT/(name+'.pdf'),bbox_inches='tight')
    plt.close(fig)

def core():
    e=pd.read_csv('results/e1.csv');packs=load();_,u=calibrate(packs['cal'])
    seqs=shape(packs['cal'][:12],u)
    initial_capacity=max(seq[0].pages for seq in seqs)
    _,j,_=one_snapshot(seqs,0,initial_capacity)
    floor=max(sum(r for n,r,w,v in j),max(n for n,r,w,v in j));p=sum(n for n,r,w,v in j)
    order=sorted(range(len(j)),key=lambda i:j[i][2])
    d=json.load(open('results/hicache_calibration.json'))['baseline_page_us']
    mem=np.unique(np.linspace(floor,p,36).astype(int));bws=np.geomspace(.3,16,48);records=[]
    z=np.zeros((len(mem),len(bws)))
    for i,m in enumerate(mem):
        for k,bw in enumerate(bws):
            delta=max(1,round(d/bw))
            plan=fixed(j,int(m),order,delta)
            z[i,k]=plan.cost==0
            records.append(dict(pack='cal',turn=0,concurrency=12,warm_capacity=initial_capacity,
                                capacity=m,bw_x=bw,page_us=delta,edd_ordered_us=plan.cost,zero=int(z[i,k])))
    pd.DataFrame(records).to_csv('results/frontier_dense.csv',index=False)
    fig,ax=plt.subplots(1,3,figsize=(13,3.5),layout='constrained')
    hist=e.extra_ms.value_counts().sort_index()
    ax[0].bar(hist.index,hist.values,width=.85,color='#28628a');ax[0].set_yscale('log')
    ax[0].set(title='Full policy vs. small-instance optimum',xlabel='Extra wait above OPT (ms)',ylabel='Cases (log scale)')
    ax[0].annotate(f'{int(hist[0])} exact',xy=(0,hist[0]),xytext=(4,hist[0]*.8),arrowprops={'arrowstyle':'-'})
    ax[1].pcolormesh(bws,mem,z,cmap=matplotlib.colors.ListedColormap(['#d9bca0','#287b75']),shading='nearest')
    boundary=[maximum_page_time(j,int(m)) for m in mem]
    ax[1].plot([d/float(v) if v and math.isfinite(v) else np.nan for v in boundary],mem,color='white',lw=1)
    ax[1].axvline(1,color='black',ls=':',lw=1)
    ax[1].set_xscale('log')
    ax[1].set(title='Calibrated trace, fixed initial state',xlabel='Bandwidth / measured HiCache rate',ylabel='Capacity (pages)')
    from matplotlib.patches import Patch
    ax[1].legend(handles=[Patch(color='#287b75',label='Zero stall'),Patch(color='#d9bca0',label='Positive stall')],fontsize=8)
    timings=pd.read_csv('results/timing.csv').query("axis=='requests'")
    for label,name in [('fixed_retention','Given order'),('first_choice_including_setup','First search decision'),('full_solve','Full policy (E)')]:
        dt=timings[timings.method==label];ax[2].plot(dt.requests,dt.median_ms,'o-',label=name,ms=3)
    ax[2].set(xscale='log',yscale='log',title='CPU planning time',xlabel='Requests',ylabel='Median milliseconds')
    ax[2].legend(fontsize=8)
    save(fig,'solver')
    main=pd.concat([pd.read_csv(f'results/paper_test{i}.csv') for i in range(1,4)])
    cl=main[main.stage=='closed'].pivot(index=['pack','concurrency','tier','bw'],columns='policy',values='J_us')
    names=['A','EDD','SPT','MDD','Nalar','CacheWise','RR-Evict','Continuum','TokenCake','TripleKV-Oracle','MIA-style','D']
    stats=[]
    for name in names:
        diff=cl.E-cl[name]
        stats.append(dict(other=name,ours_lower=int((diff<0).sum()),equal=int((diff==0).sum()),ours_higher=int((diff>0).sum()),
                          median_delta_ms=diff.median()/1000,min_delta_ms=diff.min()/1000,max_delta_ms=diff.max()/1000))
    pd.DataFrame(stats).to_csv('results/paper_paired.csv',index=False)
    point=cl.reset_index().query("concurrency==12 and tier=='critical' and bw==1").set_index('pack').drop(columns=['concurrency','tier','bw'])/1000
    point.to_csv('results/paper_critical_ms.csv')
    fig,axes=plt.subplots(1,2,figsize=(12,4.4),layout='constrained')
    sub=['A','Nalar','CacheWise','RR-Evict','TokenCake','TripleKV-Oracle','MIA-style','D','E']
    for k,pn in enumerate(point.index):
        axes[0].scatter(point.loc[pn,sub],np.arange(len(sub))+(k-1)*.16,s=32,label=pn)
    axes[0].set_yticks(np.arange(len(sub)),[POLICY_LABELS.get(n,n) for n in sub])
    axes[0].set_xlabel('Total extra wait per workload (ms, symlog)')
    axes[0].set_xscale('symlog',linthresh=5);axes[0].set_xlim(left=0)
    axes[0].set_xticks([0,10,100,1000],['0','10','100','1,000'])
    axes[0].legend(fontsize=8);axes[0].set_title('12 sessions, critical capacity, measured bandwidth')
    s=pd.DataFrame(stats).set_index('other').loc[sub[:-1]]
    left=np.zeros(len(s))
    for key,color,label in [('ours_lower','#157270','Lower'),('equal','#d1d5d5','Equal'),('ours_higher','#b35f39','Higher')]:
        axes[1].barh(range(len(s)),s[key],left=left,color=color,label=label);left+=s[key].to_numpy()
    axes[1].set_yticks(range(len(s)),[POLICY_LABELS.get(n,n) for n in s.index])
    axes[1].set_title('Full policy wait vs. each comparison');axes[1].set_xlabel('Paired settings across three test packs (108)')
    axes[1].legend(loc='lower center',bbox_to_anchor=(.5,-.29),ncol=3,fontsize=8,frameon=False)
    save(fig,'paper_cpu')
    for stage in ('snapshot','closed'):
        dta=main[main.stage==stage].pivot_table(index=['pack','concurrency','tier','bw'],columns='policy',values='J_us',aggfunc='sum')
        frame=(dta.E-dta.D).groupby(['concurrency','tier','bw']).median().unstack('bw')/1000
        frame.to_csv('results/'+stage+'_order_delta_ms.csv')
    fig,ax=plt.subplots(1,2,figsize=(9,3.5),layout='constrained')
    for a,stage in zip(ax,['snapshot','closed']):
        f=pd.read_csv('results/'+stage+'_order_delta_ms.csv',index_col=[0,1])
        vmax=max(float(np.max(np.abs(f.values))),1)
        im=a.imshow(f.values,cmap='BrBG_r',vmin=-vmax,vmax=vmax,aspect='auto')
        a.set_yticks(range(len(f)),[str(n)+' / '+t for n,t in f.index],fontsize=7)
        a.set_xticks(range(len(f.columns)),f.columns);a.set_xlabel('Bandwidth multiplier')
        a.set_title(stage.capitalize()+' median of three packs')
        fig.colorbar(im,ax=a,label='Full policy − stage 1 only (ms)')
    save(fig,'order_delta')
    original=pd.read_csv('results/e2.csv',dtype={'batch':str})
    arms=original.query("stage=='closed' and batch=='1' and u_factor==1 and policy in ['C','D','E']")
    wide=arms.pivot(index=['pack','concurrency','tier','bw_x'],columns='policy',values='J_us')/1000
    wide['D_minus_C_ms']=wide.D-wide.C
    wide['E_minus_D_ms']=wide.E-wide.D
    wide.to_csv('results/legacy_paired_ms.csv')

def disk():
    packs=load();_,u=calibrate(packs['cal'])
    raw=[json.loads(l) for l in open('results/paper_disk.jsonl')];rows=[];matched={}
    for r in raw:
        key=tuple(r[k] for k in ('pack','concurrency','turn','capacity','page_us','policy'))
        if key not in matched:
            seqs=shape(packs[r['pack']][:r['concurrency']],u)
            snap,_,hot=one_snapshot(seqs,r['turn'],r['capacity'])
            matched[key]=simulate(snap,r['capacity'],r['page_us'],r['policy'],batch=16,mode='soft',initial=hot)
        sim=matched[key]
        rows.append({**{k:v for k,v in r.items() if k!='events'},'matched_sim_J_us':sim['J_us'],
                     'matched_sim_read_pages':sim['read_pages']})
    df=pd.DataFrame(rows);df.to_csv('results/paper_disk_matched.csv',index=False)
    a=df[df.pack!='cal'].copy();a['stall_ms']=a.J_us/1000
    grouped=a.groupby(['pack','tier','policy']).agg(repetitions=('rep','nunique'),
        median_J_ms=('stall_ms','median'),min_J_ms=('stall_ms','min'),max_J_ms=('stall_ms','max'),
        median_read_pages=('read_pages','median'),median_kernel_bytes=('process_read_bytes','median'),
        matched_sim_J_us=('matched_sim_J_us','first'),matched_sim_read_pages=('matched_sim_read_pages','first'))
    grouped.to_csv('results/paper_disk_summary.csv')
    fig,axes=plt.subplots(1,2,figsize=(11,4.5),layout='constrained')
    sub=['A','Nalar','CacheWise','RR-Evict','TripleKV-Oracle','MIA-style','TokenCake','Continuum','D','E']
    for ax,tier in zip(axes,['critical','tight']):
        tier_data=grouped.xs(tier,level='tier')
        for k,pk in enumerate(sorted(a.pack.unique())):
            point=tier_data.loc[pk].loc[sub]
            mid=point.median_J_ms
            ax.errorbar(mid,np.arange(len(sub))+(k-1)*.22,
                        xerr=np.array([mid-point.min_J_ms,point.max_J_ms-mid]),fmt='o',
                        markersize=3,linewidth=.75,capsize=2,label=pk)
        ax.set_xscale('symlog',linthresh=5);ax.set_xlabel('Total extra wait (ms), median and range');ax.set_title(tier.capitalize()+' host capacity')
        ax.set_xlim(left=0);ax.set_xticks([0,10,100,1000],['0','10','100','1,000'])
        ax.set_yticks(range(len(sub)),[POLICY_LABELS.get(n,n) for n in sub])
    axes[1].legend(fontsize=8);save(fig,'paper_storage')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=['core','disk'])
    globals()[p.parse_args().stage]()

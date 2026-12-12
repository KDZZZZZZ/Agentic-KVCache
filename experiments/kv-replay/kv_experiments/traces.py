"""Freeze disjoint, tool-evidenced LMCache sessions with the pinned Qwen chat template."""
import argparse
import bisect
import csv
import gzip
import hashlib
import io
import json
import math
import random
import shutil
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

DATA_REV = '6e043b9e89865df3aec19fd5679286b683bfd70e'
MODEL_REV = '989aa7980e4cf806f80c7fef2b1adb7bc71aa306'
DATASET = 'sammshen/lmcache-agentic-traces'
MODEL = 'Qwen/Qwen2.5-1.5B-Instruct'
SHARDS = [f'train-{i:05d}-of-00005.parquet' for i in range(5)]
MODEL_FILES = ['tokenizer.json','tokenizer_config.json','config.json']
SEED = 20261210
PACKS = ['cal','test1','test2','test3']


def fetch(directory):
    directory.mkdir(parents=True,exist_ok=True)
    for name in SHARDS + MODEL_FILES:
        dst = directory/name
        if dst.exists():
            continue
        base = (f'datasets/{DATASET}/resolve/{DATA_REV}/data' if name in SHARDS
                else f'{MODEL}/resolve/{MODEL_REV}')
        part = dst.with_suffix(dst.suffix+'.part')
        with urllib.request.urlopen(f'https://huggingface.co/{base}/{name}',timeout=120) as src, part.open('wb') as out:
            shutil.copyfileobj(src,out,1024*1024)
        part.replace(dst)


def sha(path):
    with path.open('rb') as src:
        return hashlib.file_digest(src,'sha256').hexdigest()


def lcp(a,b):
    return next((i for i,(x,y) in enumerate(zip(a,b)) if x != y),min(len(a),len(b)))


def tool_transition(before,after):
    if len(after) <= len(before) or after[:len(before)] != before:
        return False
    delta = after[len(before):]
    if delta[0]['role'] != 'assistant' or delta[-1]['role'] != 'tool':
        return False
    if any(m['role'] not in ('assistant','tool') for m in delta):
        return False
    calls = {c['id'] for m in delta for c in m.get('tool_calls') or []}
    replies = {m.get('tool_call_id') for m in delta if m['role']=='tool'}
    return bool(calls) and calls == replies and None not in calls


def windows(directory):
    import pyarrow.parquet as pq
    cols = ['session_id','input.list.element.role','input.list.element.tool_call_id',
            'input.list.element.tool_calls.list.element.id','pre_gap','output_length']
    sessions = defaultdict(list)
    transitions = Counter()
    for fi,name in enumerate(SHARDS):
        offset=0
        for batch in pq.ParquetFile(directory/name).iter_batches(columns=cols,batch_size=96):
            for row in batch.to_pylist():
                s=sessions[row['session_id']]
                gap=row['pre_gap']
                ok=bool(s and gap is not None and math.isfinite(gap) and 0<=gap<=60
                        and row['output_length']>0 and tool_transition(s[-1][3],row['input']))
                if s: s[-1][3]=None
                s.append([fi,offset,ok,row['input'],row['output_length']])
                transitions['rows'] += 1
                transitions['qualified_resumes'] += ok
                offset+=1
    chosen={}
    for sid,rows in sessions.items():
        for i in range(len(rows)-6):
            group=rows[i:i+7]
            if group[0][4]>0 and all(x[2] for x in group[1:]):
                chosen[sid]=(i,[(r[0],r[1]) for r in group])
                break
    return chosen,dict(transitions,sessions=len(sessions),seven_turn_candidates=len(chosen))


def renderer(directory):
    from jinja2 import Environment
    from tokenizers import Tokenizer
    tok=Tokenizer.from_file(str(directory/'tokenizer.json'))
    cfg=json.loads((directory/'tokenizer_config.json').read_text())
    env=Environment(trim_blocks=True,lstrip_blocks=True)
    env.filters['tojson']=lambda x: json.dumps(x,ensure_ascii=False)
    template=env.from_string(cfg['chat_template'])
    def encode(msgs,generate):
        formatted=[]
        for msg in msgs:
            m={k:v for k,v in msg.items() if v is not None}
            m['content']=m.get('content','')
            for c in m.get('tool_calls',[]):
                args=c['function']['arguments']
                if isinstance(args,str):
                    try: c['function']['arguments']=json.loads(args)
                    except json.JSONDecodeError: pass
            formatted.append(m)
        wire=template.render(messages=formatted,add_generation_prompt=generate)
        return tok.encode(wire,add_special_tokens=False).ids
    return encode


def freeze(directory,out):
    import pyarrow.parquet as pq
    out.mkdir(parents=True,exist_ok=True)
    chosen,counts=windows(directory)
    ids=sorted(chosen)
    random.Random(SEED).shuffle(ids)
    encode=renderer(directory)
    accepted={}
    rejected=Counter()
    # Qualification depends only on traces, the tokenizer and the model context limit.
    for begin in range(0,len(ids),96):
        chunk=ids[begin:begin+96]
        want=defaultdict(dict)
        raw=defaultdict(list)
        for sid in chunk:
            for fi,idx in chosen[sid][1]: want[fi][idx]=sid
        for fi,lookup in want.items():
            keys=sorted(lookup)
            offset=0
            pf=pq.ParquetFile(directory/SHARDS[fi])
            for rg in range(pf.num_row_groups):
                size=pf.metadata.row_group(rg).num_rows
                left,right=bisect.bisect_left(keys,offset),bisect.bisect_left(keys,offset+size)
                if left != right:
                    for batch in pf.iter_batches(row_groups=[rg],batch_size=24):
                        end=offset+batch.num_rows
                        for idx in keys[bisect.bisect_left(keys,offset):bisect.bisect_left(keys,end)]:
                            raw[lookup[idx]].append(batch.slice(idx-offset,1).to_pylist()[0])
                        offset=end
                else: offset+=size
        for sid in chunk:
            rows=raw.pop(sid)
            if not all(tool_transition(x['input'],y['input']) for x,y in zip(rows,rows[1:])):
                rejected['full_message_prefix_changed']+=1
                continue
            turns=[]
            # The primary CPU estimate restores only the preceding input prefix.
            # Generated output is accounted for separately on a live Engine.
            for j,row in enumerate(rows):
                tokens=encode(row['input'],True)
                if len(tokens)+row['output_length']>32768:
                    rejected['first_window_over_context']+=1
                    break
                reuse=lcp(tokens,turns[-1]['ids']) if turns else 0
                turns.append(dict(ids=tokens,output=row['output_length'],
                                  gap_us=round(row['pre_gap']*1e6) if j else 0,
                                  prior_input_lcp=reuse))
            if len(turns)==7:
                accepted[sid]=dict(sid=sid,model=rows[0]['model'],start=chosen[sid][0],turns=turns)
            if len(accepted)==80: break
        if len(accepted)==80: break
    width=min(20,len(accepted)//4)
    if width<8: raise RuntimeError(f'Only {len(accepted)} accepted sessions')
    selected=list(accepted)[:4*width]
    rows=[]
    for pos,pack in enumerate(PACKS):
        group=[accepted[s] for s in selected[pos::4]]
        with (out/(pack+'.json.gz')).open('wb') as raw_file:
            with gzip.GzipFile(filename='',fileobj=raw_file,mode='wb',compresslevel=3,mtime=0) as gz:
                with io.TextIOWrapper(gz,encoding='utf8') as f:
                    json.dump(group,f,separators=(',',':'))
        for rank,session in enumerate(group):
            for j,t in enumerate(session['turns']):
                rows.append(dict(pack=pack,rank=rank,sid=session['sid'],source_model=session['model'],
                                 turn=j,source_turn=session['start']+j,input_tokens=len(t['ids']),
                                 prescribed_output=t['output'],pre_gap_us=t['gap_us'],
                                 prior_input_lcp=t['prior_input_lcp']))
    with (out/'turns.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    manifest=dict(dataset=DATASET,dataset_sha=DATA_REV,license='CC-BY-4.0',
                  tokenizer=MODEL,tokenizer_sha=MODEL_REV,model_license='Apache-2.0',
                  page_tokens=64,seed=SEED,pre_gap_unit='seconds',max_gap_s=60,
                  source_hashes={n:sha(directory/n) for n in SHARDS+MODEL_FILES},
                  selection=counts,checked=len(accepted)+sum(rejected.values()),
                  rejected=dict(rejected),sessions_per_pack=width,formal_per_pack=min(width,12),
                  file_hashes={p.name:sha(p) for p in sorted(out.glob('*.json.gz'))})
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2))
    print(json.dumps({k:manifest[k] for k in ('selection','checked','rejected','sessions_per_pack')}))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path)
    parser.add_argument('--out',type=Path,default=Path('frozen'))
    args=parser.parse_args()
    fetch(args.directory)
    freeze(args.directory,args.out)

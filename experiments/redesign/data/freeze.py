"""Build session-disjoint paper workloads. Input selection never consults a policy score."""
import argparse
import bisect
import copy
import csv
import gzip
import hashlib
import json
import statistics
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import pyarrow.parquet as pq

from fetch_sources import ARCHIVE, FREE, FREE_HASHES, LMCACHE, TRACE_SHA, TRACE_URL, WEEKS, digest

sys.path.insert(0, str(ARCHIVE))
from traces import SHARDS, lcp, renderer, tool_transition, windows

HERE = Path(__file__).resolve().parent
SPLITS = ('cal', 'test1', 'test2')
SEED = 'kv-replay/redesign/2026-12-11/v1'


def ordered(ids, salt):
    return sorted(ids, key=lambda x: hashlib.sha256(f'{SEED}/{salt}/{x}'.encode()).digest())


def gzjson(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.partial')
    with tmp.open('wb') as dst, gzip.GzipFile(filename='', fileobj=dst, mode='wb', mtime=0, compresslevel=4) as f:
        f.write(json.dumps(obj, separators=(',', ':'), ensure_ascii=False).encode())
    tmp.replace(path)


def old_ids(path):
    with path.open(encoding='utf-8') as f:
        return {r['sid'] for r in csv.DictReader(f)}


def first_chains(sequences):
    counts = {}
    for depth in (6, 3, 1):
        chosen = {}
        for sid, rows in sequences.items():
            for i in range(len(rows) - depth + 1):
                if all(rows[i:i + depth]):
                    chosen[sid] = rows[i:i + depth]
                    break
        counts[depth] = len(chosen)
        if len(chosen) >= 192 or depth == 1:
            return chosen, depth, counts


def record(n, gap, use):
    return dict(n_pages=int(n), gap_us=round(gap), use_us=round(use))


def freeinference(raw):
    excluded = old_ids(ARCHIVE / 'results/freeinference_sessions.csv')
    sequences = defaultdict(list)
    seen, hashes, rows, qualified = set(), {}, 0, 0
    for week in WEEKS:
        p = raw / f'free-{week}.parquet'
        hashes[p.name] = digest(p)
        if hashes[p.name] != FREE_HASHES[week]:
            raise ValueError(f'FreeInference checksum mismatch for {week}')
        last = {}
        for batch in pq.ParquetFile(p).iter_batches(batch_size=24, columns=['session_id','step','start_ms','end_ms','step_trigger','block_ids']):
            for row in batch.to_pylist():
                sid = row['session_id']
                rows += 1
                if sid in excluded:
                    continue
                prev = last.get(sid)
                last[sid] = row
                item = None
                if prev and all(v is not None for v in (prev['end_ms'],row['start_ms'],row['end_ms'])):
                    gap = row['start_ms'] - prev['end_ms']
                    use = row['end_ms'] - row['start_ms']
                    a, b = prev['block_ids'] or [], row['block_ids'] or []
                    if (row['step_trigger'] == 'tool' and row['step'] > prev['step'] and
                        0 <= gap <= 60000 and use >= 0 and len(a) > 1 and lcp(a,b) >= len(a)-1):
                        item = record(len(a)-1,gap*1000,use*1000)
                        qualified += 1
                sequences[sid].append(item)
        seen.update(last)
    choices, depth, counts = first_chains(sequences)
    return choices, {}, dict(dataset='FreeInference', unit='16-token tiktoken chained block', page_tokens=16,
        baseline_page_us=500, anchor='declared native-block transfer-cost scenario',
        source=FREE['dataset'], revision=FREE['revision'], weeks=WEEKS, hashes=hashes,
        rows=rows, sessions_after_exclusion=len(seen), excluded_old_ids=len(excluded), depth=depth,
        eligible_by_depth=counts, qualified_transitions=qualified,
        pages='previous block chain minus final possibly partial block; corroborated against next hash chain',
        gap='next request start minus previous request end, conditional on tool trigger, [0,60s]',
        use='current request end minus start, service-duration proxy for page holding'), None


def stamp(value):
    return datetime.fromisoformat(value.replace('Z', '+00:00')).timestamp()


def measured_transition(prev, cur):
    if (not prev or cur['round_index'] != prev['round_index']+1 or cur.get('current_user_message_count') != 0
        or cur.get('current_tool_result_count') != 1 or len(prev.get('tools') or []) != 1):
        return None
    call, = prev['tools']
    results = [e for e in cur['timing_events'] if e['event_type'] == 'tool_result']
    if (len(results) != 1 or not call.get('tool_call_id') or call['tool_call_id'] != results[0].get('tool_call_id')
        or not all((call.get('emitted_at'),call.get('result_at'),results[0].get('timestamp')))):
        return None
    ready = stamp(call['result_at'])
    if abs(stamp(results[0]['timestamp'])-ready) > .001:
        return None
    end = [stamp(e['timestamp']) for e in cur['timing_events'] if e.get('timestamp') and e['event_type'] in ('text','tool_call')]
    if not end:
        return None
    gap, use = ready-stamp(call['emitted_at']), max(end)-ready
    n = (prev.get('input_tokens_total') or 0)//64
    if (0 <= gap <= 60 and 0 < use and n > 0 and
        (cur.get('prefix_tokens') or 0)//64 >= n and cur.get('model') == prev.get('model')):
        return record(n,gap*1e6,use*1e6)
    return None


def tracelab(raw, anchor):
    p = raw/'syfi_coding_trace.jsonl.gz'
    if digest(p) != TRACE_SHA:
        raise ValueError('TraceLab release checksum mismatch')
    last, users, sequences = {}, {}, defaultdict(list)
    rows = qualified = 0
    with gzip.open(p, 'rt', encoding='utf-8') as src:
        for row in map(json.loads,src):
            sid = row['session_id']
            item = measured_transition(last.get(sid),row)
            sequences[sid].append(item)
            last[sid] = {k:row.get(k) for k in ('tools','round_index','input_tokens_total','model')}
            users[sid] = row.get('user') or f'unattributed/{sid}'
            rows += 1
            qualified += item is not None
    choices, depth, counts = first_chains(sequences)
    return choices, {}, dict(dataset='TraceLab',unit='projected 64-provider-token page',page_tokens=64,
        baseline_page_us=anchor,anchor='Qwen 64-token equivalent transfer-cost scenario',
        source=TRACE_URL,revision='v0.0.1',hashes={p.name:TRACE_SHA},rows=rows,source_sessions=len(last),
        depth=depth,eligible_by_depth=counts,qualified_transitions=qualified,excluded_old_ids=0,
        pages='previous input tokens // 64; next provider prefix count confirms sufficient reported volume; token identity unavailable',
        gap='single previous tool call emitted-to-result; exact call ID matched at next round; no intervening user message',
        use='tool result to last visible assistant text or tool-call event in the next round, service-duration proxy'), users


def lmcache(raw, anchor):
    hashes = {name:digest(raw/name) for name in LMCACHE['source_hashes']}
    if hashes != LMCACHE['source_hashes']:
        raise ValueError('LMCache or tokenizer checksum mismatch')
    chosen, counts = windows(raw)
    excluded = old_ids(ARCHIVE/'frozen/turns.csv')
    wanted = defaultdict(dict)
    for sid in chosen.keys()-excluded:
        for fi, idx in chosen[sid][1]:
            wanted[fi][idx] = sid
    accepted, payloads, rejected = {}, {}, Counter()
    last, turns, invalid = {}, defaultdict(list), set()
    encode = renderer(raw)
    for fi, lookup in sorted(wanted.items()):
        keys = sorted(lookup)
        pf = pq.ParquetFile(raw/SHARDS[fi]); offset = 0
        for rg in range(pf.num_row_groups):
            size = pf.metadata.row_group(rg).num_rows
            if bisect.bisect_left(keys,offset)==bisect.bisect_left(keys,offset+size):
                offset += size
                continue
            for batch in pf.iter_batches(row_groups=[rg],batch_size=12,columns=['input','pre_gap','model','output_length']):
                end = offset+batch.num_rows
                for idx in keys[bisect.bisect_left(keys,offset):bisect.bisect_left(keys,end)]:
                    sid = lookup[idx]
                    if sid in invalid:
                        continue
                    row = batch.slice(idx-offset,1).to_pylist()[0]
                    before = last.get(sid)
                    ids = encode(copy.deepcopy(row['input']),True)
                    prior = turns[sid][-1]['ids'] if before is not None else []
                    reuse = lcp(prior,ids) if prior else 0
                    reason = None
                    if len(ids)+row['output_length']>32768:
                        reason = 'context_limit'
                    elif before is not None and not tool_transition(before,row['input']):
                        reason = 'full_message_prefix_changed'
                    elif before is not None and (len(prior)//64 == 0 or len(prior)//64 != reuse//64):
                        reason = 'incomplete_prior_page_prefix'
                    if reason:
                        invalid.add(sid); rejected[reason]+=1
                        last.pop(sid,None); turns.pop(sid,None)
                        continue
                    turns[sid].append(dict(ids=ids,output=row['output_length'],
                        gap_us=round(row['pre_gap']*1e6) if prior else 0,prior_input_lcp=reuse))
                    last[sid] = row['input']
                    if len(turns[sid])==7:
                        seq=turns.pop(sid); last.pop(sid)
                        accepted[sid]=[record(len(prev['ids'])//64,cur['gap_us'],1000+1000*cur['output']) for prev,cur in zip(seq,seq[1:])]
                        payloads[sid]=dict(sid=sid,model=row['model'],start=chosen[sid][0],turns=seq)
                offset=end
    return accepted,payloads,dict(dataset='LMCache',unit='Qwen 64-token KV page',page_tokens=64,
        baseline_page_us=anchor,anchor='local HiCacheFile 16-page submit-to-visible median per page',
        source=LMCACHE['dataset'],revision=LMCACHE['dataset_sha'],model_revision=LMCACHE['tokenizer_sha'],hashes=hashes,
        selection=counts,excluded_old_ids=len(excluded),depth=6,eligible_by_depth={6:len(accepted)},rejected=dict(rejected),
        pages='full previous Qwen input pages, individually verified with next token prefix and matching tool call IDs',
        gap='trace pre_gap in seconds, capped by selection at 60s; includes any inter-request overhead',
        use='1ms + 1ms per current prescribed output token, a scenario proxy'),None


def freeze(raw, out, name, anchor):
    choices,payloads,meta,users = {'lmcache':lambda:lmcache(raw,anchor),'freeinference':lambda:freeinference(raw),'tracelab':lambda:tracelab(raw,anchor)}[name]()
    if len(choices)<24:
        raise ValueError(f'only {len(choices)} eligible sessions for {name}')
    ids = ordered(choices,name)
    if users is None:
        packs = {split:ids[i::3][:64] for i,split in enumerate(SPLITS)}
    else:
        # Deterministic size-balanced allocation of complete developer groups, before observing outcomes.
        by_user=defaultdict(list)
        for sid in ids: by_user[users[sid]].append(sid)
        groups={s:[] for s in SPLITS}
        for user in sorted(ordered(by_user,name+'/user'),key=lambda u:-len(by_user[u])):
            groups[min(SPLITS,key=lambda s:len(groups[s]))].extend(by_user[user])
        packs={s:ordered(groups[s],name)[:64] for s in SPLITS}
        meta['developer_counts']={s:len({users[x] for x in ids_}) for s,ids_ in packs.items()}
        for i,s in enumerate(SPLITS):
            assert all(set(map(users.get,packs[s])).isdisjoint(map(users.get,packs[t])) for t in SPLITS[i+1:])
    selected=[x for ss in packs.values() for x in ss]
    assert len(set(selected))==len(selected)
    cal=[r for sid in packs['cal'] for r in choices[sid]]
    global_med=round(statistics.median(r['use_us'] for r in cal))
    def bucket(n): return 0 if n<=96 else 1 if n<=192 else 2
    estimates={b:round(statistics.median(vals)) if vals else global_med for b in range(3)
               for vals in [[r['use_us'] for r in cal if bucket(r['n_pages'])==b]]}
    sets={s:[dict(session_id=sid, records=[dict(r,u_hat_us=estimates[bucket(r['n_pages'])]) for r in choices[sid]]) for sid in ss] for s,ss in packs.items()}
    meta.update(basis='new',split_seed=SEED,eligible=len(choices),split_counts={s:len(ss) for s,ss in packs.items()},
        unused_eligible=len(choices)-len(selected),calibration='cal-only median holding proxy by previous pages <=96, <=192, >192; empty bin uses pooled cal median',
        u_hat_by_bucket=estimates,old_session_overlap=0,sessions_shared_between_splits=0)
    path=out/(name+'.json.gz'); gzjson(path,dict(**meta,sets=sets))
    meta['file_sha256']=digest(path)
    if payloads:
        meta['gpu_sha256']={}
        for s,ss in packs.items():
            if len(ss)<12: raise ValueError(f'insufficient LMCache agents for {s}')
            target=out/'gpu'/(s+'.json.gz');gzjson(target,[payloads[sid] for sid in ss[:12]])
            meta['gpu_sha256'][s]=digest(target)
    (out/(name+'.manifest.json')).write_text(json.dumps(meta,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    print(name,meta['split_counts'],meta['eligible_by_depth'],path,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name',choices=['lmcache','freeinference','tracelab'])
    parser.add_argument('--raw',type=Path,required=True)
    parser.add_argument('--out',type=Path,default=HERE)
    parser.add_argument('--calibration',type=Path,default=HERE.parent/'resource/results/calibration.json')
    args=parser.parse_args(); anchor=json.loads(args.calibration.read_text())['baseline_page_us']
    freeze(args.raw,args.out,args.name,anchor)

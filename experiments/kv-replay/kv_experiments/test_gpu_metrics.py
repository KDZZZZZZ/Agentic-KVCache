"""Check per-request timing, tier counters and the target calibration contract."""
import csv
import json
import tempfile
from pathlib import Path
from gpu_analyze import analyze
from gpu_calibrate import freeze,request_ownership
from gpu_suite import prepare_files


def write_log(path, events):
    path.write_text(''.join(json.dumps(e)+'\n' for e in events))


def check():
    with tempfile.TemporaryDirectory() as scratch:
        root=Path(scratch)
        folder=root/'runs/pilot_native_cal/attempt-001'
        folder.mkdir(parents=True)
        row=dict(policy='A',phase='pilot',tier='critical',pack='cal',run_id='pilot_native_cal',restores=3)
        (folder/'status.json').write_text(json.dumps(dict(status='finished',row=row,process_read_bytes_after_prime=4096)))
        pool=dict(host_tokens=64000,device_tokens=32768,page_bytes=1835008)
        events=[dict(event='discovery',pool=pool),dict(event='warm_state',coverage={},at_us=0)]
        telemetry=[]
        for i,n in enumerate((50,120,250)):
            for turn in (0,1):
                rid=f'{i}-{turn}';t=10000*i+1000*turn
                events.append(dict(event='request',sid=str(i),turn=turn,rid=rid,due_us=t,sent_us=t+2,
                    first_us=t+8,last_us=t+20,output_tokens=12,input_tokens=n*64,actual_lcp_pages=n if turn else 0,
                    output_sha='abc',meta=dict(cached_tokens=n*64-5,cached_tokens_details=dict(host=12,device=3,storage=4))))
                if turn:
                    a=t*1000
                    for kind,us in [('bound',0),('bound',1),('released',8),('bound',10),('released',13)]:
                        telemetry.append(dict(event='request_kv_'+kind,at_ns=a+us*1000,rid=rid))
        write_log(folder/'client.jsonl',events);write_log(folder/'engine-io.jsonl',telemetry)
        assert set(request_ownership(telemetry).values())=={11}
        cfg=freeze(root/'runs',{},dict(page_bytes=1835008,baseline_page_us=500))
        assert cfg['service_us_by_bucket']==[11]*3 and cfg['calibration_bucket_counts']==[1]*3
        assert analyze(root/'runs',root/'out')['complete']==1
        with (root/'out/runs.csv').open() as f:result=next(csv.DictReader(f))
        assert result['kv_row_spans']=='3' and result['cached_host_tokens']=='36'
        assert result['verified_prior_input_miss_tokens']=='15' and result['ttft_le_1ms']=='3'
        cache=root/'disk';cache.mkdir();(cache/'a.bin').write_bytes(b'x'*4096)
        assert prepare_files(cache,'cold_hint')==dict(mode='cold_hint',files=1,logical_bytes=4096)
    return dict(source='fixture with chunked extend and retract/rebind',row_spans=3,
                expected_microseconds=11,target_calibration='passed',aggregate='passed',file_cache_hint='passed')


if __name__=='__main__':
    result=check();Path('results/gpu_metrics_contract.json').write_text(json.dumps(result,indent=2));print(result)

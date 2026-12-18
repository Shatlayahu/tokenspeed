import json,sys,math,statistics
from pathlib import Path
out=Path(sys.argv[1])
logs=(out/'server.log').read_text(errors='replace')
c=sys.argv[2]
for marker in ('[HW4ConvStride] enabled='+c[1],f'[HW4OutputO] enabled={c[0]} BM=16 BV={32+96*int(c[0])} '):
    if marker not in logs: raise RuntimeError('Missing '+marker)
rows={}
for load,files,n in [('low',[out/'low.json'],20),('high',[out/'high.json'],20),
                     ('dynamic',[out/'dynamic'/f'round_{i:02d}.json' for i in range(1,9)],8)]:
    data=[json.loads(p.read_text()) for p in files]
    for p,j in zip(files,data):
        if not (j['summary']['requests']==n==j['quality']['total']==j['quality']['passed'] and len(j['session_records'])==8):
            raise RuntimeError(f'Check quality/count in {p}')
    def total(k): return sum(j['summary'][k] for j in data)
    wall=total('wall_s')
    r=dict(requests=total('requests'),passed=sum(j['quality']['passed'] for j in data),wall_s=wall,
           input_tokens=total('input_tokens'),output_tokens=total('output_tokens'),
           input_tps=total('input_tokens')/wall,output_tps=total('output_tokens')/wall,
           request_sum_s=total('model_request_wall_sum_s'),tool_wait_sum_s=total('simulated_tool_wait_sum_s'))
    sessions=[s for j in data for s in j['session_records']]
    requests=[q for s in sessions for q in s['requests']]
    if len(requests)!=r['requests']: raise ValueError('Request record mismatch')
    for key,items in [('ttft_s',requests),('tpot_s',requests),('request_latency_s',requests),('completion_s',sessions)]:
        v=sorted(i[key] for i in items if i[key] is not None)
        r[key]=dict(n=len(v),p50=statistics.median(v),p95=v[math.ceil(.95*len(v))-1]) if v else dict(n=0)
    rows[load]=r
    print(load,r['passed'],'passed, wall',round(wall,3),'output tok/s',round(r['output_tps'],3))
(out/'summary.json').write_text(json.dumps(rows,indent=2))

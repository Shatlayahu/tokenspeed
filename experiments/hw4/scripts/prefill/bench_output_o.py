"""Ascend OutputO microbenchmark. Run from the TokenSpeed venv, outside a live server.
One visible NPU, synthetic inputs with TP=2 shard shapes. Does not edit the repo.
"""
import argparse
import csv
import importlib
import inspect
import math
import os
from pathlib import Path
import random
import runpy
import statistics as st
import sys

CASES = [(13,), (31,), (32,), (33,), (63,), (64,), (65,), (124,), (130,),
         (127, 138), (64, 123, 250), (128, 137, 166, 200)]
BASE = (16, 32)
CONFIGS = [BASE, (16,64), (16,128), (32,32), (32,64), (32,128)]

def variant(mod, bm, bv):
    # Reuse the original Triton JIT object and change only Python launch arguments.
    if (bm,bv) == BASE:
        return mod.chunk_fwd_o
    src = inspect.getsource(mod.chunk_fwd_o)
    for old,new in [('BM = 16',f'BM = min({bm}, BT)'),
                    ('BV=bv,', f'BV={bv},')]:
        if src.count(old)!=1:
            raise ValueError('Unexpected chunk_o.py, missing unique anchor '+old)
        src=src.replace(old,new)
    ns=vars(mod).copy()
    exec(compile(src,'<OutputO launch variant>','exec'),ns)
    return ns['chunk_fwd_o']

def tag(cfg):
    return '%dx%d'%cfg

def timed(fn, kw, reps):
    start=torch.npu.Event(enable_timing=True)
    end=torch.npu.Event(enable_timing=True)
    start.record()
    for _ in range(reps):
        out=fn(**kw)
    end.record()
    end.synchronize()
    ms=start.elapsed_time(end)/reps
    if not math.isfinite(ms) or ms<=0:
        raise ValueError('invalid NPU timing')
    return ms

def make_inputs(lens, hg, hv):
    # Let the unmodified GDN compute h, v_new, normalized q/k and cumulative g.
    T=sum(lens)
    def rand(*shape):
        return torch.randn(*shape).bfloat16().to('npu:0')
    q,k=rand(1,T,hg,128),rand(1,T,hg,128)
    v=rand(1,T,hv,128)*0.5
    g=torch.nn.functional.logsigmoid(torch.randn(1,T,hv)).to('npu:0')
    beta=torch.rand(1,T,hv).sigmoid().bfloat16().to('npu:0')
    state=(rand(len(lens),hv,128,128)*0.01).contiguous()
    cu=torch.tensor([0]+[sum(lens[:i+1]) for i in range(len(lens))],dtype=torch.int32,device='npu:0')
    captured=[]
    orig=chunk.chunk_fwd_o
    def capture(*args,**kwargs):
        bound=inspect.signature(orig).bind(*args,**kwargs)
        captured.append(dict(bound.arguments))
        return orig(*args,**kwargs)
    try:
        chunk.chunk_fwd_o=capture
        result=api(q,k,v,g,beta,scale=128**-0.5,initial_state=state.clone(),
                   cu_seqlens=cu,qk_l2norm=True,output_final_state=True,solution='triton')
        torch.npu.synchronize()
    finally:
        chunk.chunk_fwd_o=orig
    if len(captured)!=1:
        raise RuntimeError('Expected one OutputO invocation, got '+str(len(captured)))
    ref=result.out.float().cpu()
    if not torch.isfinite(ref).all():
        raise ValueError('non-finite baseline')
    oracle=None
    if lens in [(13,),(130,),(127,138)]:
        norm=tests['l2norm_reference']
        o,s=tests['torch_prefill_reference'](norm(q.cpu()),norm(k.cpu()),v.cpu(),g.cpu(),
                                            beta.cpu(),state.cpu(),cu.cpu(),128**-0.5)
        oracle=o.float()
        close(ref,oracle)
        close(result.final_state.float().cpu(),s.float(),0.03)
        print('CPU reference OK',lens)
    return captured[0],ref,oracle

def close(a,b,atol=0.02):
    torch.testing.assert_close(a,b,atol=atol,rtol=0.02)

def summarize(rows):
    # Equal one-call weight per case, not per real Agent workload.
    for cfg in CONFIGS:
        if len(rows[cfg])!=len(CASES):
            print(tag(cfg),'INCOMPLETE',len(rows[cfg]),'/',len(CASES))
            continue
        a=rows[BASE]
        b=rows[cfg]
        print('%s  suite speedup %.3fx  slowest case %.3fx  faster %d/%d'%
              (tag(cfg),sum(a)/sum(b),min(x/y for x,y in zip(a,b)),
               sum(x>y for x,y in zip(a,b)),len(a)))

def main():
    global torch,chunk,api,tests
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo',type=Path,default=Path(__file__).resolve().parents[4])
    p.add_argument('--model',default='9B',choices=['4B','9B'])
    p.add_argument('--reps',type=int,default=15)
    p.add_argument('--rounds',type=int,default=5)
    p.add_argument('--check',action='store_true')
    args=p.parse_args()
    if args.reps<1 or args.rounds<1:
        p.error('rounds and reps must be positive')
    import json
    config=json.loads((Path(os.getenv('TS_MODEL_ROOT',Path.home()/'models'))/('Qwen3.5-'+args.model)/'config.json').read_text())
    c=config.get('text_config',config)
    dims=[c['linear_'+k] for k in ('num_key_heads','num_value_heads','key_head_dim','value_head_dim')]
    if dims!=[16,32,128,128]:
        raise ValueError('unexpected model geometry '+str(dims))
    root=args.repo.resolve()/'tokenspeed-kernel'
    sys.path.insert(0,str(root/'python'))
    os.environ["TS_HW4_OUTPUT_O"]="0"
    import torch
    import torch_npu
    torch.set_num_threads(1)
    torch.manual_seed(1234)
    randomizer=random.Random(1234)
    prefix='tokenspeed_kernel.ops.attention.gdn'
    mod=importlib.import_module(prefix+'._triton.chunk_o')
    chunk=importlib.import_module(prefix+'._triton.chunk')
    api=importlib.import_module(prefix).gdn_chunk_prefill
    tests=runpy.run_path(str(root/'test/standalone_gdn_ascend.py'))
    print('Source',mod.__file__,'visible',os.environ.get('ASCEND_RT_VISIBLE_DEVICES'))
    if not Path(mod.__file__).resolve().is_relative_to(root) or chunk.chunk_fwd_o is not mod.chunk_fwd_o:
        raise RuntimeError('Unexpected kernel import path')
    if mod._HW4_OUTPUT_O: raise RuntimeError('Expected BV32 baseline')
    fns={cfg:variant(mod,*cfg) for cfg in CONFIGS}
    print('Launch variants ready. TP=2 shard: Hg=8 H=16 K=V=128')
    if args.check: return
    torch.npu.set_device(0)
    rows={cfg:[] for cfg in CONFIGS}
    path=Path('output_o_%s_%d.csv'%(args.model,os.getpid()))
    print('CSV',path.resolve())
    with torch.no_grad(),path.open('x',newline='') as f:
        csvout=csv.writer(f)
        csvout.writerow(['lengths','BM','BV','max_abs','exact','median_ms','speedup','samples_ms'])
        # Start with a realistic 64-token block size for compilation tests.
        for lens in sorted(CASES,key=lambda x:x!=(130,)):
            print('\nLengths',lens)
            kw,ref,oracle=make_inputs(lens,dims[0]//2,dims[1]//2)
            errors={}
            for cfg,fn in list(fns.items()):
                try:
                    val=fn(**kw).float().cpu()
                    close(val,ref)
                    if oracle is not None: close(val,oracle)
                    errors[cfg]=((val-ref).abs().max().item(),torch.equal(val,ref))
                    for _ in range(3): fn(**kw)
                    torch.npu.synchronize()
                except Exception as e:
                    print('FAILED',tag(cfg),type(e).__name__,str(e)[:550])
                    if cfg==BASE: raise
                    del fns[cfg]
                    torch.npu.synchronize()
            samples={cfg:[] for cfg in fns}
            for r in range(args.rounds):
                order=list(fns)
                randomizer.shuffle(order)
                for cfg in order:
                    samples[cfg].append(timed(fns[cfg],kw,args.reps))
            base=st.median(samples[BASE])
            for cfg,times in samples.items():
                ms=st.median(times)
                err,exact=errors[cfg]
                rows[cfg].append(ms)
                print('%s %8.4f ms %6.3fx  max_err=%.6g exact=%s'%(tag(cfg),ms,base/ms,err,exact))
                csvout.writerow(['+'.join(map(str,lens)),*cfg,err,exact,ms,base/ms,' '.join(map(str,times))])
            f.flush()
    print('\nSummary (synthetic, single TP shard)')
    summarize(rows)
    if len(fns)!=len(CONFIGS): raise RuntimeError('Incomplete benchmark')

if __name__=='__main__':
    main()

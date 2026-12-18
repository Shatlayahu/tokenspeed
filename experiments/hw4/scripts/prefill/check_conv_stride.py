"""Compare original and dynamic-stride Prefill Conv on a single Ascend device."""
import argparse, csv, hashlib, importlib.util, itertools, os, sys, tempfile
from pathlib import Path

D, SLOTS = 4096, 12
CASES = [(1,), (2,), (3,), (7,), (8,), (9,), (127,), (128,), (129,),
         (133,163,170), (300,361), (128,217,377), (300,300,294),
         (1536,), (1664,), (1,2,3,7,8,9,63,128)]
def sources(repo):
    path=repo/'python/tokenspeed/runtime/layers/attention/linear/causal_conv1d.py'
    b=path.read_text()
    a=b
    for optimized,base in [('do_not_specialize=["seqlen", "stride_o_dim"],','do_not_specialize=["seqlen"],'),
                           ('    stride_o_dim: tl.int32,  # HW4: dynamic output stride','    stride_o_dim: tl.constexpr,')]:
        if a.count(optimized)!=1: raise ValueError('Unexpected Conv source '+optimized)
        a=a.replace(optimized,base,1)
    for name,source in [('baseline',a),('dynamic',b)]:
        print(name,hashlib.sha256(source.encode()).hexdigest())
    return a,b

def load(tmp,name,src):
    path=tmp/(name+'.py')
    path.write_text(src)
    spec=importlib.util.spec_from_file_location(name,path)
    mod=importlib.util.module_from_spec(spec)
    sys.modules[name]=mod
    spec.loader.exec_module(mod)
    return mod.causal_conv1d_fn

def reference(x,w,initial,lens,slots,flags):
    # Independent CPU depthwise cross-correlation, oldest input first.
    y=torch.empty(x.shape,dtype=torch.float32)
    state=initial.clone()
    start=0
    for n,slot,use in zip(lens,slots,flags):
        hist=initial[slot] if use else torch.zeros_like(initial[slot])
        z=torch.cat([hist,x[:,start:start+n]],1)
        state[slot]=z[:,-3:]
        z=z.float()
        acc=torch.zeros((D,n))
        for j in range(4):
            acc.addcmul_(z[:,j:j+n],w[:,j:j+1].float())
        y[:,start:start+n]=torch.nn.functional.silu(acc)
        start+=n
    return y,state

def check(fns,lens,layout,mode):
    n=sum(lens)
    slots=[8,2,10,1,7,3,9,5][:len(lens)]
    flags=[mode=='warm' or (mode=='mixed' and i%2==0) for i in range(len(lens))]
    x=(torch.randn(n,D)*0.5).bfloat16()
    w=(torch.randn(D,4)*0.2).bfloat16()
    initial=(torch.randn(SLOTS,D,3)*0.5).bfloat16()
    ref,state_ref=reference(x.T,w,initial,lens,slots,flags)
    unused=sorted(set(range(SLOTS))-set(slots))
    def run(fn):
        if layout=='packed':
            inp=x.to(device).T
        else:
            buf=torch.zeros((n,D+256),dtype=x.dtype,device=device)
            buf[:,:D].copy_(x)
            inp=buf[:,:D].T
            if torch.empty_like(inp).stride(0)!=n:
                inp=inp.contiguous()
        cu=torch.tensor([0,*itertools.accumulate(lens)],dtype=torch.int32,device=device)
        meta=build(cu,torch.tensor(lens,dtype=torch.int32,device='cpu'),8)
        state=initial.to(device)
        out=fn(inp,w.to(device),None,conv_states=state,query_start_loc=cu,
               cache_indices=torch.tensor(slots,dtype=torch.int32,device=device),
               has_initial_state=torch.tensor(flags,dtype=torch.bool,device=device),
               activation='silu',prefill_metadata=meta)
        torch.npu.synchronize()
        if out.shape!=inp.shape or out.dtype!=inp.dtype: raise ValueError('Bad output shape or dtype')
        return out.cpu(),state.cpu(),tuple(inp.stride()),tuple(out.stride())
    a,sa,ia,oa=run(fns[0])
    b,sb,ib,ob=run(fns[1])
    def err(u,v): return (u.float()-v.float()).abs().max().item()
    def same(u,v): return torch.equal(u.contiguous().view(torch.int16),v.contiguous().view(torch.int16))
    row=dict(lengths=str(lens),tokens=n,mode=mode,layout=layout,input_stride=str(ia),
             output_stride=str(oa),layout_ok=ia==ib and oa==ob and (layout=='packed' or oa[0]==n),
             output_exact=same(a,b),state_exact=same(sa,sb),max_abs=err(a,b),state_max_abs=err(sa,sb),
             unused_ok=all(same(z[unused],initial[unused]) for z in (sa,sb)),
             state_ref_ok=all(same(z,state_ref) for z in (sa,sb)),
             cpu_max_abs=max(err(a,ref),err(b,ref)),
             cpu_ok=all(torch.allclose(z.float(),ref,atol=0.02,rtol=0.02) for z in (a,b)))
    row['passed']=all(row[k] for k in ('layout_ok','output_exact','state_exact','unused_ok','state_ref_ok','cpu_ok'))
    return row

def main():
    global torch,device,build
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check',action='store_true',help='Load both kernels and metadata only')
    parser.add_argument('--repo',type=Path,default=Path(__file__).resolve().parents[4])
    args=parser.parse_args()
    hw=Path.cwd()
    src=sources(args.repo)
    visible=os.getenv('ASCEND_RT_VISIBLE_DEVICES','')
    if not visible.isdigit(): parser.error('Specify one visible device, e.g. ASCEND_RT_VISIBLE_DEVICES=4')
    sys.path[:0]=[str(args.repo/p) for p in ['python','tokenspeed-kernel/python','tokenspeed-kernel-npu/python']]
    import torch, torch_npu
    from tokenspeed_kernel.ops.attention.gdn._triton.causal_conv1d_metadata import build_causal_conv1d_prefill_metadata as build
    torch.set_num_threads(2)
    device=torch.device('npu:0')
    torch.npu.set_device(device)
    torch.manual_seed(20261217)
    cases=[(l,'dynamic',m) for l in CASES for m in (['cold','warm','mixed'] if len(l)>1 else ['cold','warm'])]
    cases += [(l,'packed','mixed') for l in [CASES[9],CASES[-1]]]
    with tempfile.TemporaryDirectory(dir=hw) as td:
        fns=[load(Path(td),name,s) for name,s in zip(('hw4_static_conv','hw4_dynamic_conv'),src)]
        print('LOAD OK device',visible,'cases',len(cases),'D',D)
        if args.check: return
        passed=0
        with tempfile.NamedTemporaryFile(dir=hw,prefix='conv_stride_',suffix='.csv',mode='w',delete=False,newline='') as f:
            print('CSV',f.name)
            for i,case in enumerate(cases,1):
                print(i,case,flush=True)
                row=check(fns,*case)
                if i==1:
                    writer=csv.DictWriter(f,fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                f.flush()
                passed+=int(row['passed'])
                if not row['passed']: print('FAIL',row)
        print('PASS',passed,'/',len(cases),'CSV',f.name)
        if passed!=len(cases): raise SystemExit(1)
if __name__=='__main__': main()

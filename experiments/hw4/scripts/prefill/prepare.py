"""Make a disposable import tree for each run. Fail closed on source drift."""
import ast, hashlib, json, os, shutil, sys
from pathlib import Path

def replace(s,a,b):
    if s.count(a)!=1:
        raise ValueError(f'Expected one match for {a!r}, found {s.count(a)}')
    return s.replace(a,b,1)

def prepare(root,tmp,out,config):
    pkg=tmp/'tokenspeed'
    shutil.copytree(root/'python/tokenspeed',pkg,ignore=shutil.ignore_patterns('__pycache__','*.pyc','.git'))
    path=pkg/'runtime/layers/attention/linear/causal_conv1d.py'
    src=path.read_text()
    edits=[('do_not_specialize=["seqlen", "stride_o_dim"],','do_not_specialize=["seqlen"],'),
           ('    stride_o_dim: tl.int32,  # HW4: dynamic output stride','    stride_o_dim: tl.constexpr,')]
    original=src
    for a,b in edits:
        original=replace(original,a,b)
    raw=src if config[1]=='1' else original
    marker='PAD_SLOT_ID = -1'
    changed=replace(raw,marker,marker+'\nprint("[HW4ConvStride] enabled='+config[1]+'", __file__, flush=True)')
    ast.parse(changed)
    path.write_text(changed)
    cli=pkg/'cli/_argsplit.py'
    args=cli.read_text()
    if 'gateway_startup_timeout: int = 300' not in args:
        cli.write_text(replace(args,'gateway_startup_timeout: int = 60','gateway_startup_timeout: int = 300'))
    ast.parse(cli.read_text())
    (out/'conv.json').write_text(json.dumps(dict(config=config,conv_sha256_before_marker=hashlib.sha256(raw.encode()).hexdigest(),gateway_timeout_s=300),indent=2))

if __name__=='__main__':
    prepare(*(Path(x) for x in sys.argv[1:4]),sys.argv[4])

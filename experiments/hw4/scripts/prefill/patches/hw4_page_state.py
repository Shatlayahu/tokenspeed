"""Run from tokenspeed-hw4-final. Isolated 9B page checkpoint experiment."""
import csv, difflib, json, os, re, shutil, subprocess, sys, tempfile
from pathlib import Path
from statistics import mean

ROOT=Path.cwd()
HW=Path.home()/'hw4'
INDEX=HW/'latest_page_state_root'
REL=Path('experiments/hw4/scripts/prefill')
CPP=Path('tokenspeed-scheduler/csrc/scheduler/operations/forward.cpp')
HELPER=r'''
namespace {
// HW4: #2527 reverted the unconditional chunk cut because every long prompt
// paid one extra prefill round. 0 reproduces that behaviour; a positive value
// cuts only where the checkpoint lands far enough in to earn the round.
std::int32_t hw4PageMinTokens() {
    static const std::int32_t value = [] {
        const char* p = std::getenv("HW4_PAGE_MIN_TOKENS");
        const std::int32_t parsed = p ? std::atoi(p) : 0;
        return parsed > 0 ? parsed : 0;
    }();
    return value;
}

bool hw4PageEnabled() {
    static const bool enabled = [] {
        const char* p = std::getenv("HW4_PAGE_STATE");
        const bool v = p && std::string(p) == "1";
        spdlog::info("[HW4PageMode] enabled={} min_tokens={}", static_cast<int>(v), hw4PageMinTokens());
        return v;
    }();
    return enabled;
}

// Only split a chunk that would otherwise finish. A future turn may reuse
// its last full page. Leave all existing junctions and replay windows intact.
std::int32_t hw4PageTarget(const CacheCoordinator& coord, std::int32_t prompt) {
    if (!hw4PageEnabled()) return 0;
    const auto page = coord.PrefixGranularity();
    if (page <= 0 || prompt <= page || prompt % page == 0) return 0;
    const auto tail = prompt % page;
    if (tail < coord.ReplayWindowTokens()) return 0;
    if (prompt-tail < hw4PageMinTokens()) return 0;
    for (std::int32_t i=0; i<coord.NumGroups(); ++i) {
        if (coord.GroupIsState(i)) return prompt-tail;
    }
    return 0;
}
std::int32_t hw4PageSize(std::int32_t pos, std::int32_t count,
                         std::int32_t left, std::int32_t target) {
    if (count == left && target > pos && target-pos < count) return target-pos;
    return count;
}
}  // namespace

'''
def patch(s):
    def edit(a,b):
        nonlocal s
        if s.count(a)!=1: raise ValueError('Unexpected scheduler source: '+a)
        s=s.replace(a,b)
    a='Scheduler::AdmissionMatch Scheduler::matchPrefixAtAdmission('
    edit(a,HELPER+a)
    edit('const std::int32_t tokens_this_round = source ==','const std::int32_t hw4_original = source ==')
    a='    if (tokens_this_round == 0) {'
    edit(a,'''    const auto hw4_target = config_.role == Role::kFused && !config_.disable_prefix_cache
        ? hw4PageTarget(coordinator_, request->PrefillSize()) : 0;
    const auto tokens_this_round = junction_tokens > hit_tokens ? hw4_original :
        hw4PageSize(hit_tokens, hw4_original, unscheduled, hw4_target);
'''+a)
    a='    const std::int32_t prefill_tokens = PrefillChunkTokens(coordinator_, first_pos,'
    edit(a,'    const std::int32_t hw4_original = PrefillChunkTokens(coordinator_, first_pos,')
    a='    if (prefill_tokens == 0) {'
    edit(a,'''    const auto hw4_target = config_.role == Role::kFused && !config_.disable_prefix_cache
        ? hw4PageTarget(coordinator_, request->PrefillSize()) : 0;
    const auto prefill_tokens = cache_progress.junction_tokens > first_pos ? hw4_original :
        hw4PageSize(first_pos, hw4_original, unscheduled, hw4_target);
'''+a)
    a='    if (first_pos >= cache_progress.junction_tokens) {'
    edit(a,'''    const bool hw4_extra = hw4_target > 0 && first_pos == hw4_target &&
        !ends_at_junction && request->NumComputedTokens() == first_pos;
'''+a)
    edit('ends_at_junction ? PublicationPoint::kOwnerContinues','(ends_at_junction || hw4_extra) ? PublicationPoint::kOwnerContinues')
    a='    request->CacheProgressRef() = std::move(cache_progress);\n    return fsm::SchedulePrefillEvent'
    edit(a,'''    if (hw4_extra) {
        spdlog::info("[HW4PageSaved] rid={} pos={}", request->Id(), first_pos);
    }
'''+a)
    return s

def build():
    b=Path(tempfile.mkdtemp(dir=HW,prefix='page_state.'))
    print('ROOT',b)
    pkg='tokenspeed-scheduler'
    shutil.copytree(ROOT/pkg,b/pkg,ignore=shutil.ignore_patterns('build','.git','__pycache__','*.so'))
    old=(b/CPP).read_text()
    new=patch(old)
    (b/CPP).write_text(new)
    (b/'page.patch').write_text(''.join(difflib.unified_diff(old.splitlines(True),new.splitlines(True),'a/'+str(CPP),'b/'+str(CPP))))
    (b/REL).mkdir(parents=True)
    shutil.copy2(ROOT/REL/'build.sh',b/REL/'build.sh')
    env=dict(os.environ,TS_RUN_ROOT=str(b),HW4_PAGE_STATE='0',HW4_PAGE_MIN_TOKENS='0')
    subprocess.run(['bash',str(b/REL/'build.sh')],env=env,cwd=b,check=True)
    sched=Path((b/'scheduler.path').read_text().strip())
    so,=sched.glob('tokenspeed_scheduler/tokenspeed_scheduler_ext*.so')
    data=so.read_bytes()
    if b'HW4PageMode' not in data or b'HW4Trace' in data: raise RuntimeError('Wrong build')
    subprocess.run(['bash',str(ROOT/REL/'run.sh'),'9b','11','--check'],env=env,check=True)
    seed=Path((HW/'latest_state_trace_root').read_text().strip())/'cache/9b/11'
    dst=b/'cache/9b/11'
    if seed.is_dir() and not dst.exists():
        dst.parent.mkdir(parents=True,exist_ok=True)
        subprocess.run(['cp','-a','--reflink=auto',str(seed),str(dst)],check=True)
    INDEX.write_text(str(b)+'\n')
    print('BUILD OK',b)

def records(d):
    data={}
    for name in ['low.json','high.json']+[f'dynamic/round_{i:02d}.json' for i in range(1,9)]:
        j=json.loads((d/name).read_text())
        for session in j['session_records']:
            for r in session['requests']:
                key=(name,r['session'],r['turn'])
                if key in data: raise ValueError('Duplicate request')
                data[key]=tuple(r[k] for k in ('messages','output','prompt_tokens','completion_tokens','finish_reason'))
    if len(data)!=104: raise ValueError('Request count')
    return data

def stats(d,mode,ref,min_tokens):
    s=(d/'server.log').read_text(errors='replace')
    if set(re.findall(r'\[HW4PageMode\] enabled=(\d+)',s))!={mode}:raise ValueError('Mode not verified')
    seen=set(re.findall(r'\[HW4PageMode\] enabled=\d+ min_tokens=(\d+)',s))
    if seen!={str(min_tokens)}:raise ValueError(f'Threshold not verified: {seen}')
    history=s.rsplit('[Scheduler] flush cache completed',1)[-1]
    saved=set(re.findall(r'\[HW4PageSaved\] rid=(\S+)',history))
    kv={};fin=[]
    for line in history.splitlines():
        if '[CheckpointBoundary]' in line:
            a=dict(re.findall(r'(\w+)=([\w-]+)',line))
            kv[a['request']]=int(a['kv_boundary']),int(a['resume_boundary'])
        if 'Finish: obj=GenerateReqInput' not in line:continue
        r=re.search(r"\brid='([^']+)'",line)
        v=[re.search("'"+k+"': "+r"(\d+)",line) for k in ('prompt_tokens','completion_tokens','cached_tokens')]
        if r and all(v) and (int(v[0][1]),int(v[1][1]))!=(1,1):
            fin.append((r[1],int(v[0][1]),int(v[2][1])))
    if len(fin)!=84 or len({r[0] for r in fin})!=84:raise ValueError(f'Unexpected count {len(fin)}')
    dyn=fin[20:]
    j=json.loads((d/'summary.json').read_text())['dynamic']
    if sum(p for _,p,c in dyn)!=j['input_tokens']: raise ValueError('Prompt mismatch')
    gaps=[kv.get(r,(0,0))[0]-c for r,p,c in dyn if kv.get(r,(0,0))[1]==c]
    data=records(d)
    if data.keys()!=ref.keys():raise ValueError('Session/turn mismatch')
    return dict(mode=mode,min_tokens=min_tokens,passed=j['passed'],prompt=j['input_tokens'],out=j['output_tokens'],
        wall=round(j['wall_s'],4),tps=round(j['output_tps'],4),ttft50=j['ttft_s']['p50'],ttft95=j['ttft_s']['p95'],
        cached=sum(c for r,p,c in dyn),remain=sum(p-c for r,p,c in dyn),
        extra_high=sum(r in saved for r,p,c in fin[:20]),extra_dynamic=sum(r in saved for r,p,c in dyn),
        gap_tokens=sum(gaps) if len(gaps)==64 else 'NA',changed104=sum(data[k]!=ref[k] for k in ref),
        output_diff104=sum(data[k][1]!=ref[k][1] for k in ref),path=str(d))

def run(seq):
    if seq not in ('01','10','0110'):raise ValueError('Use 01, 10 or 0110')
    b=Path(INDEX.read_text().strip())
    min_tokens=int(os.environ.get('HW4_PAGE_MIN_TOKENS') or 0)
    if min_tokens<0:raise ValueError('HW4_PAGE_MIN_TOKENS must not be negative')
    out=Path(tempfile.mkdtemp(dir=b,prefix='compare.'))
    print('COMPARE',out,'min_tokens',min_tokens)
    rows=[]
    for i,mode in enumerate(seq,1):
        log=out/f'run_{i}.log'
        print('RUN',i,'mode',mode,log)
        env=dict(os.environ,TS_RUN_ROOT=str(b),HW4_PAGE_STATE=mode,HW4_PAGE_MIN_TOKENS=str(min_tokens))
        with log.open('w') as f:
            rc=subprocess.run(['bash',str(ROOT/REL/'run.sh'),os.environ.get('HW4_MODEL','9b'),'11'],env=env,stdout=f,stderr=subprocess.STDOUT).returncode
        msg=log.read_text(errors='replace')
        paths=re.findall(r'^RESULT_DIR=(.+)$',msg,re.M)
        if rc or not paths:
            print(msg[-2000:]);raise RuntimeError('Run failed, see '+str(log))
        d=Path(paths[-1].strip())
        if i==1:ref=records(d)
        row=stats(d,mode,ref,min_tokens)
        print('RESULT',row)
        rows.append(row)
        with (out/'results.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(row));w.writeheader();w.writerows(rows)
        if mode=='1' and row['extra_dynamic']+row['extra_high']==0:raise RuntimeError('No new checkpoints observed')
    for m in '01':
        group=[r for r in rows if r['mode']==m]
        print('MODE',m,'mean wall',round(mean(r['wall'] for r in group),4),
              'aggregate TPS',round(sum(r['out'] for r in group)/sum(r['wall'] for r in group),4),
              'mean remaining',mean(r['remain'] for r in group))
    print('DONE',out)
if __name__=='__main__':
    if sys.argv[1:]==['build']:build()
    elif len(sys.argv)==3 and sys.argv[1]=='run':run(sys.argv[2])
    else:raise SystemExit('build | run 01 | run 10 | run 0110')
    
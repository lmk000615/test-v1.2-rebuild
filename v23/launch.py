"""One command for yellow-zone V2.3. Model processes are isolated to avoid conflicting upstream imports."""
import argparse,os,sys,subprocess,json,time
from pathlib import Path
from restore import HERE,restore,require,sha,index
def call(file,*args):
    cmd=[sys.executable,'-B','-X','utf8','-u',str(HERE/file),*map(str,args)]
    print('>',file,*args,flush=True)
    subprocess.run(cmd,check=True)
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--work',type=Path,required=True,help='external working directory')
    p.add_argument('--v12',type=Path,help='existing v1.2 root or 01_raw')
    p.add_argument('--key',type=Path,help='alternative offline V23.key')
    p.add_argument('--runtime',type=Path,help='existing runtime root or download destination')
    p.add_argument('--offline',action='store_true',help='only verify resources already on disk')
    p.add_argument('--stage',choices=['data','prepare','before','after','all','report','final'],default='all')
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--batch',type=int,default=1,help='encoder microbatch, 1 preserves per-event preprocessing')
    p.add_argument('--ids',default='1,2,3,4,5,6,7,8,9,10,11',help='worker subset, never skips baseline barrier')
    p.add_argument('--mode',choices=['main','nohard','roots','tail'],default='main')
    a=p.parse_args()
    work=a.work.resolve();runtime=(a.runtime or work/'runtime').resolve()
    require(not work.is_relative_to(HERE.parent) and not runtime.is_relative_to(HERE.parent),'use external paths')
    require(a.batch>=1,'batch')
    ids=[int(i) for i in a.ids.split(',')]
    require(len(ids)==len(set(ids)) and all(1<=i<=11 for i in ids),'ids')
    seeds=(17,43,89)
    data=work/'data';runs=work/'runs'
    for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='1'
    os.environ.update(PYTHONDONTWRITEBYTECODE='1',PYTHONUTF8='1',TOKENIZERS_PARALLELISM='false')
    if a.offline:os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    def barrier(post=False):
        for i in range(1,12):
            root=runs/str(i)
            run=root/'run.json'
            require(run.is_file(),f'Missing baseline {i}. Run --stage before.')
            meta=json.loads(run.read_text('utf8'))
            require(meta['inventory']==index()['inventory'] and meta['encode_batch']==a.batch and meta['model']==i,'baseline mismatch')
            for file,h in meta['code'].items():
                require(sha(HERE/file)==h,'protocol changed. Use a new --work directory.')
            for d in [root/'pre']+([root/f's{s}'/'post' for s in seeds] if post else []):
                require((d/'done.json').exists(),f'unfinished {d}')
                done=json.loads((d/'done.json').read_text('utf8'))
                require(done['summary']==sha(d/'summary.json'),f'summary mismatch {d}')
                if d.name=='post':require(done['weights']==sha(d.parent/'adapter.pt'),d)
    def report(final=False):
        if final:barrier(True)
        src=runs
        target=work/('final.html' if final else 'development.html')
        call('report.py','--runs',src,'--out',target,*(['--unseal'] if final else []))
        print('Report',target)
    if a.stage in ('report','final'):
        report(a.stage=='final');return
    restore(data,a.v12,a.key)
    if a.stage=='data':return
    if a.stage in ('prepare','before','all') or a.mode=='tail':
        call('weights.py','--runtime',runtime,'--ids',a.ids,*(['--offline'] if a.offline else []))
        if a.stage=='prepare':return
    def execute(phase):
        for i in ids:
            call('adapt.py','--data',data,'--runtime',runtime,'--runs',runs,'--device',a.device,
                 '--id',i,'--phase',phase,'--mode',a.mode,'--batch',a.batch,'--seeds',*seeds)
    if a.stage in ('before','all'):execute('before')
    if a.stage in ('after','all'):
        barrier()
        if a.mode=='tail':barrier(True)
        execute('after')
    report()
if __name__=='__main__':main()

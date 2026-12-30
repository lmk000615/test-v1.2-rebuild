"""Rebuild into a NEW sibling directory. Never overwrite the delivered package or input projects."""
import os,sys,subprocess,hashlib,json,shutil,argparse
from pathlib import Path
here=Path(__file__).resolve().parent
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--name',default='SED_V21_rebuilt')
    ap.add_argument('--fresh',action='store_true',help='Ignore the prior pair-score cache')
    ap.add_argument('--reuse-checked-audit',action='store_true',help='Replay packaging with the frozen local screening tables')
    args=ap.parse_args()
    if not __debug__ or sys.version_info<(3,11):raise RuntimeError('Use Python 3.11+ without -O')
    if args.fresh and args.reuse_checked_audit:ap.error('Choose only one screening mode')
    if not args.name.isascii() or not args.name.replace('_','').replace('-','').isalnum():ap.error('Use a new simple directory name')
    if args.reuse_checked_audit:ap.error('Internal audit tables are not distributed. Use --fresh instead.')
    if not os.environ.get('SED_INPUT_ROOT'):ap.error('Set SED_INPUT_ROOT first')
    out=Path(os.environ['SED_INPUT_ROOT']).resolve()/args.name
    out.mkdir(exist_ok=False)
    env=dict(os.environ,SED21_OUT=str(out),PYTHONDONTWRITEBYTECODE='1',PYTHONUTF8='1')
    def run(stage,*options):
        print(stage,flush=True)
        subprocess.run([sys.executable,'-B','-X','utf8',str(here/(stage+'.py')),*options],check=True,env=env,cwd=here)
    run('freeze')
    if args.reuse_checked_audit:
        with (here/'screen_lock.json').open(encoding='utf8') as h:locked=json.load(h)
        for name,expected in locked.items():
            p=here/'audit'/name
            assert hashlib.sha256(p.read_bytes()).hexdigest()==expected
            shutil.copyfile(p,out/'audit'/name)
    else:
        run('near',*(['--fresh'] if args.fresh else []))
        run('exact')
    for stage in ('decide','package','verify_sources','seal'):run(stage)
    assert hashlib.sha256((out/'release/FILES.csv').read_bytes()).hexdigest()=='8a4172b1fd1c559e15f956eb3f6bdd55237d869cf03d0cbc864b319489b6cad8','Release hash changed'
    if (here/'release/FILES.csv').exists():
        assert (here/'release/FILES.csv').read_bytes()==(out/'release/FILES.csv').read_bytes(),'Rebuilt file list differs'
        print('All released file hashes match.')
    print(out/'release')
if __name__=='__main__':main()

"""Seal the standalone deliverable, then run its validators without access to parent code."""
from source import *
import subprocess
def seal():
    assert json.loads((AUD/'verification.json').read_text(encoding='utf8'))['passed']
    for file,to in [('loader.py',TRAIN/'loader.py'),('verify_release.py',REL/'verify_release.py'),('RELEASE.md',REL/'README.md')]:
        shutil.copyfile(HOME/file,to)
    rows=[dict(path=p.relative_to(REL).as_posix(),bytes=p.stat().st_size,sha256=sha(p))for p in sorted(REL.rglob('*')) if p.is_file() and p!=REL/'FILES.csv' and '__pycache__' not in p.parts]
    write(REL/'FILES.csv',rows)
    logs=[]
    for name,args in [('verify_release.py',[]),('eval_offline/evaluate.py',['verify']),('train_full/loader.py',[])]:
        p=subprocess.run([sys.executable,'-B','-X','utf8',str(REL/name),*args],cwd=REL,env={k:v for k,v in os.environ.items() if k not in ('SED_INPUT_ROOT','SED_OUTPUT','SED21_OUT')},stdout=subprocess.PIPE,stderr=subprocess.STDOUT,encoding='utf-8')
        print(p.stdout,flush=True)
        assert p.returncode==0,name
        logs.append(dict(command=name,arguments=args,output=p.stdout.strip()))
    save(AUD/'acceptance.json',dict(status='PASS',training_run=False,files=len(rows),manifest_sha256=sha(REL/'FILES.csv'),package_bytes=sum(r['bytes']for r in rows)+(REL/'FILES.csv').stat().st_size,tests=logs))
    print('SHA256',sha(REL/'FILES.csv'),flush=True)
if __name__=='__main__':seal()

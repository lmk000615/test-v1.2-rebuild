"""V2.1 offline restoration. Standard library. No downloads or training."""
import argparse,csv,hashlib,io,os,shutil,sys,wave,zipfile
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from rebuild import snapshot,records
from partition import OMIT_AB,ADD_C,EXPECTED,SEED_HASH,RELEASE_HASH
def check(ok,text):
    if not ok:raise ValueError(text)
def sha(p):
    with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def plan():
    z=sorted(records(snapshot('full'),'final_labels'),key=lambda r:r['audio_id'])
    groups={f'G_{n:05d}'for n in (1,9,31,38,39,42,44,45,47,48)}
    ab=[r for r in z if r['split']=='train' and r['grade'] in ('A','B') and r['split_group'] in groups]
    cs=[r for r in z if r['split']=='train' and r['grade']=='C']
    check((len(ab),len(cs))==(2861,3083),'wrong snapshot')
    out=sorted([r for j,r in enumerate(ab)if j not in OMIT_AB]+[cs[j]for j in ADD_C],key=lambda r:r['audio_id'])
    data=''.join('|'.join(r[k]for k in ('audio_id','sound_id','grade','raw_sha256','clip_sha256'))+'\n'for r in out)
    check(hashlib.sha256(data.encode()).hexdigest()==EXPECTED,'wrong split')
    return out
def rows(p):
    with p.open(encoding='utf-8-sig',newline='')as h:return list(csv.DictReader(h))
def verify(out,items):
    for sub,k in [('audio','clip_sha256'),('original','raw_sha256')]:
        path=out/'train_full'/sub
        check({p.name for p in path.iterdir()}=={r['audio_id']+'.wav'for r in items},str(path))
        for r in items:
            p=path/(r['audio_id']+'.wav')
            check(sha(p)==r[k],str(p))
    if (out/'FILES.csv').exists():
        check(sha(out/'FILES.csv')==RELEASE_HASH,'expected V2.1 FILES.csv')
        locked=rows(out/'FILES.csv')
        check(len(locked)==7422,'release size')
        for r in locked:
            p=out/r['path']
            if not r['path'].startswith(('train_full/audio/','train_full/original/')):
                check(sha(p)==r['sha256'],str(p))
        print('PASS FULL V2.1, 7422 files, V2.0 evaluation preserved')
    else:
        check(rows(out/'train_full/membership.csv')==[{k:r[k]for k in ('audio_id','sound_id','grade','anchor_id','clip_sha256','raw_sha256')} for r in items],'membership mismatch')
        print('PASS AUDIO ONLY. Not a full release. No review masks or evaluation kit.')
    print('2846 clips + 2846 originals, 152 historical SIDs, A289 B2455 C102')
def build(args,items):
    out=args.out.resolve()
    tmp=out.with_name(out.name+'.building')
    check(not out.exists() and not tmp.exists(),'Choose a new --out, including a fresh .building path')
    check(args.v12 and args.v12.is_dir(),'Specify --v12 <directory containing 01_raw and 03_sound_bank>')
    src=args.v12.resolve()
    check(not out.is_relative_to(src) and not out.is_relative_to(HERE.parent),'Keep --out outside the source and repository')
    if args.seed:check(sha(args.seed)==SEED_HASH,'seed archive mismatch')
    tmp.mkdir(parents=True)
    check(shutil.disk_usage(tmp).free>1500000000,'need 1.5 GB free')
    t=tmp/'train_full'
    for folder in ('audio','original'):(t/folder).mkdir(parents=True)
    for r in items:
        for p,folder in [(src/'01_raw'/r['raw_path'],'original'),(src/r['clip_path'],'audio')]:
            check(p.resolve().is_relative_to(src) and p.is_file(),str(p))
            shutil.copyfile(p,t/folder/(r['audio_id']+'.wav'))
    if args.seed:
        with zipfile.ZipFile(args.seed) as a:
            for name in a.namelist():
                path=tmp/name
                check(path.resolve().is_relative_to(tmp) and not path.exists(),name)
                path.parent.mkdir(exist_ok=True,parents=True)
                with a.open(name) as f,path.open('xb')as h:shutil.copyfileobj(f,h)
    else:
        with (t/'membership.csv').open('w',encoding='utf-8-sig',newline='')as h:
            w=csv.DictWriter(h,fieldnames=['audio_id','sound_id','grade','anchor_id','clip_sha256','raw_sha256'],extrasaction='ignore')
            w.writeheader();w.writerows(items)
        (tmp/'AUDIO_ONLY.txt').write_text('Only full waveforms and historical IDs. No V2.1 supervision, no evaluation kit. Do not train from historical SIDs alone.',encoding='utf8')
    verify(tmp,items)
    tmp.rename(out);print(out)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['build','verify'])
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--v12',type=Path)
    p.add_argument('--seed',type=Path)
    a=p.parse_args()
    if a.action=='verify':verify(a.out,plan())
    else:build(a,plan())

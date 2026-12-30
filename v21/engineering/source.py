"""Read-only sources. Never import or execute the historical training pipeline."""
from pathlib import Path
import os, sys, csv, json, wave, io, hashlib, collections, re, shutil, math
from collections import Counter,defaultdict
sys.dont_write_bytecode=True
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
import numpy as np
HOME=Path(__file__).resolve().parent
BASE=Path(os.environ.get('SED_INPUT_ROOT', HOME.parent)).resolve()
V2=BASE/'SED_Dataset_V2'
P=BASE/'开集自定义环境音'/'Custom-Appliance-SED'
V=P/'10_versions/v1.2'
M=V/'04_metadata'
PRE=BASE/'SED_V2_B_Recovery'
EVAL=V2/'release/eval_offline'
OUT=Path(os.environ.get('SED21_OUT',HOME)).resolve()
assert OUT==HOME or all(d!=OUT and not OUT.is_relative_to(d) for d in (V2,P,PRE,BASE/'17类声音事件检测',BASE/'SED_Candidate_20261228',BASE/'SED_Review_20261228'))
AUD=OUT/'audit'
REL=OUT/'release'
TRAIN=REL/'train_full'
def read(p):
    with Path(p).open('r',encoding='utf-8-sig',newline='') as h:return list(csv.DictReader(h))
def ix(p,k='audio_id'):
    z=read(p);q={r[k]:r for r in z};assert len(q)==len(z);return q
def write(p,items,keys=None):
    p=Path(p);assert p.resolve().is_relative_to(OUT)
    p.parent.mkdir(parents=True,exist_ok=True);items=list(items)
    with p.open('w',encoding='utf-8-sig',newline='') as h:
        w=csv.DictWriter(h,fieldnames=keys or list(items[0]),lineterminator='\n')
        w.writeheader();w.writerows(items)
def save(p,x):
    assert p.resolve().is_relative_to(OUT)
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(x,ensure_ascii=False,indent=2,sort_keys=True)+'\n',encoding='utf-8')
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def digest(x):return hashlib.sha256(x).hexdigest()
def joined(x):return '|'.join(sorted(set(x)-{''}))
def loadwav(p,expected=None,sr=16000):
    data=Path(p).read_bytes()
    if expected:assert digest(data)==expected,p
    with wave.open(io.BytesIO(data),'rb') as w:
        assert w.getsampwidth()==2 and w.getframerate()==sr,(p,w.getparams())
        raw=np.frombuffer(w.readframes(w.getnframes()),'<i2').reshape(-1,w.getnchannels())
        assert len(raw)==w.getnframes() and len(raw)>0
    return raw
def mono(x):return x[:,0] if x.shape[1]==1 else np.rint(x.astype(np.float64).mean(1)).astype('<i2')
def fit4(x):
    if len(x)>64000:
        s=(len(x)-64000)//2;return x[s:s+64000]
    z=64000-len(x);return np.pad(x,(z//2,z-z//2))
def group(z,k):
    r=defaultdict(list)
    for i in z:r[i[k] if isinstance(k,str)else k(i)].append(i)
    return r
def vals(z,k):return {r[k]for r in z if r.get(k)}
def dependencies(i):
    return {i,G[i]['anchor_id'],G[i]['basis_center'],G[i]['basis_held']}-{''}
def close(z):
    z=set(z)
    while True:
        new=z|set().union(*(dependencies(i)for i in z))
        if new==z:return z
        z=new
def raw(i):return V/'01_raw'/L[i]['raw_path']
def clip(i):return V/S[i]['clip_path']
def raw_in(i):
    x=loadwav(raw(i),S[i]['raw_sha256'])
    assert digest(x)==S[i]['pcm_sha256'] and len(x)==int(L[i]['raw_samples'])
    return x
def event(i):
    x=loadwav(clip(i),S[i]['clip_sha256'])
    assert x.shape==(int(S[i]['clip_end'])-int(S[i]['clip_start']),1)
    return x[:,0]
def views(x):
    yield 'mono',mono(x)
    if x.shape[1]>1:
        for j in range(x.shape[1]):yield 'ch'+str(j),np.ascontiguousarray(x[:,j])
S=ix(V2/'manifests/source_allocation.csv')
G=ix(V2/'agents/02/graph_nodes.csv')
L=ix(M/'final_labels.csv')
O=ix(V2/'audit/reserve_overlay.csv')
D=ix(V2/'manifests/lineage_r2.csv')
OLD=ix(V/'06_splits/train/train.csv')
CORE=ix(V2/'manifests/train/real_full.csv')
FROZEN=read(V2/'manifests/catalogue.csv')
NON=[r for r in FROZEN if r['partition']!='train']
LEG=read(V2/'manifests/legacy17_eval.csv')+read(V2/'agents/01/r4/manifest.csv')
HELD={i for i,r in O.items() if r['role'] in {'calibration','development','real_eval'}}
ACTIVE=set(S)&set().union(*(vals(NON,k)for k in ('audio_id','origin_id','parent_id','paired_id','background','background2')))
PROTECTED=close(HELD)
AB={i for i in OLD if S[i]['partition']=='train'}
POOL=AB|set(CORE)
SCOPE=close(POOL)
assert len(POOL)==2957 and len(HELD)==356 and len(CORE)==117 and len(ACTIVE)==302 and ACTIVE<=HELD
assert not SCOPE & PROTECTED and len(NON)==4018 and len(LEG)==64
assert set(CORE)-AB=={i for i in CORE if S[i]['grade']=='C'}
assert all(S[i]['split']=='train' for i in SCOPE)

"""Immutable V2.3 snapshot recovery. No downloads or model execution."""
import argparse,csv,hashlib,io,json,os,sys,tempfile,wave,zipfile
from collections import Counter
from pathlib import Path
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
HERE=Path(__file__).resolve().parent
PACK=HERE/'pack'
SCOPE=b'custom-sed/v2.3/freeze-01'
def require(ok,what):
    if not ok: raise ValueError(what)
def digest(data): return hashlib.sha256(data).hexdigest()
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def rows(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def index():return json.loads((PACK/'index.json').read_text('utf8'))
def wrapkey(inputs,salt):
    return HKDF(algorithm=hashes.SHA256(),length=32,salt=salt,info=SCOPE).derive(
        b''.join(hashlib.sha512(p.read_bytes()).digest() for p in inputs))
def seal(key,data,aad):
    nonce=os.urandom(12)
    return nonce+AESGCM(key).encrypt(nonce,data,SCOPE+aad)
def unlock(key,data,aad):return AESGCM(key).decrypt(data[:12],data[12:],SCOPE+aad)
def key_from_raw(root,idx):
    raw=root/'01_raw' if (root/'01_raw').is_dir() else root
    files={};wanted={x['bytes'] for x in idx['anchors']}
    require(raw.is_dir(),f'No v1.2 directory: {raw}')
    for p in raw.rglob('*'):
        if p.suffix.lower()=='.wav' and p.is_file() and p.stat().st_size in wanted:
            files[sha(p)]=p
            if all(x['sha256'] in files for x in idx['anchors']):break
    require(all(x['sha256'] in files for x in idx['anchors']),'v1.2 anchor missing. Use --key or a complete local v1.2/01_raw.')
    k=wrapkey([files[x['sha256']] for x in idx['anchors']],bytes.fromhex(idx['salt']))
    return unlock(k,bytes.fromhex(idx['wrapped']),b'/local')
def safe(root,rel):
    p=(root/rel).resolve()
    require(p.is_relative_to(root.resolve()) and p!=root.resolve(),f'unsafe {rel}')
    return p
def validate(data,rebuild=False):
    idx=index()
    require(sha(data/'inventory.json')==idx['inventory'],'wrong inventory')
    inventory=json.loads((data/'inventory.json').read_text('utf8'))
    for rel,h in inventory.items():
        require(sha(safe(data,rel))==h,rel)
    tr=rows(data/'train.csv');bg=rows(data/'negative.csv')
    ev=rows(data/'eval/catalog.csv');au=rows(data/'augmentation.csv')
    sizes=Counter(r['sid'] for r in tr)
    require((len(tr),len(bg),len(ev),len(sizes),len(au),min(sizes.values()),max(sizes.values()))==(3364,40,2243,76,3172,12,56),'counts')
    require(len({r['parent'] for r in tr})==192 and len({r['dependency'] for r in tr})==67,'lineage')
    require(len(rows(data/'hard.csv'))==35 and len(rows(data/'relations.csv'))==2850,'supervision')
    seen=set();ids=set()
    for i,r in enumerate(tr+bg+ev):
        t=i<len(tr)+len(bg)
        p=safe(data if t else data/'eval',r['path'])
        require(r['audio_id'] not in ids,r['audio_id'])
        ids.add(r['audio_id'])
        with wave.open(str(p),'rb') as w:
            require((w.getframerate(),w.getsampwidth(),w.getnchannels())==(16000,2,1) and w.getnframes()>0,p)
            h=digest(w.readframes(w.getnframes()))
        if t:
            require(h==r['pcm'] and h not in seen,p)
            seen.add(h)
        else:require(h not in seen and sha(p)==r['sha256'],p)
    counts={}
    for dom in sorted(set(r['domain'] for r in ev)):
        with (data/'eval/release'/dom/'trials.csv').open(encoding='utf-8-sig',newline='') as f:
            counts[dom]=sum(1 for _ in csv.DictReader(f))
    require(counts==dict(internal=3456,visual=107712,real17=6912,stress=4608,dsp=512,fihi=784),counts)
    if rebuild:
        sys.path.insert(0,str(data))
        from common import audio
        from acoustics.augment import augment
        paths={r['audio_id']:r['path'] for r in tr}
        for r in au:
            y,_=augment(audio(paths[r['parent']]),int(r['seed']),int(r['profile']))
            require(digest(y.astype('<i2').tobytes())==r['pcm'],r['audio_id'])
        print('Re-rendered 3172 variants in memory, all PCM identical')
    print('V2.3 PASS | 3364 targets / 192 roots / 76 SID + 40 BG | 2243 eval | 123984 trials |',idx['inventory'])
def restore(data,raw=None,key=None,rebuild=False):
    if data.exists():return validate(data,rebuild)
    require(not data.resolve().is_relative_to(HERE.parent),'choose a new directory outside git')
    idx=index()
    require(key or raw,'First run needs --v12 /path/to/v1.2 or --key /path/to/V23.key')
    k=bytes.fromhex(key.read_text('ascii').strip()) if key else key_from_raw(raw,idx)
    data.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=data.parent,prefix='.V23-') as td:
        tmp=Path(td); z=tmp/'snapshot.zip'; out=tmp/'data';out.mkdir()
        with z.open('xb') as f:
            for part in idx['parts']:
                rel=part['file'];b=safe(PACK,rel).read_bytes()
                require(digest(b)==part['sha256'],rel)
                f.write(unlock(k,b,rel.encode()))
        require(sha(z)==idx['zip_sha256'],'incomplete zip')
        with zipfile.ZipFile(z) as arc:
            for name in arc.namelist():
                p=safe(out,name);p.parent.mkdir(parents=True,exist_ok=True)
                with p.open('xb') as f:f.write(arc.read(name))
        validate(out,rebuild)
        out.rename(data)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--v12',type=Path)
    p.add_argument('--key',type=Path)
    p.add_argument('--rebuild-check',action='store_true')
    a=p.parse_args()
    restore(a.data.resolve(),a.v12,a.key,a.rebuild_check)

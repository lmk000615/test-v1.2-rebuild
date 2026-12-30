"""Validate a copied V2.1 release without source projects or model weights. Python 3.11 + NumPy."""
from pathlib import Path
import sys,hashlib,json,csv,wave,io,collections
sys.dont_write_bytecode=True
import numpy as np
ROOT=Path(__file__).resolve().parent
T=ROOT/'train_full'
E=ROOT/'eval_offline'
sys.path.insert(0,str(T))
from loader import Corpus
def read(p):
    with p.open('r',encoding='utf-8-sig',newline='') as h:return list(csv.DictReader(h))
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def validate():
    if not __debug__:raise RuntimeError('Run without -O')
    table=read(ROOT/'FILES.csv')
    files={p.relative_to(ROOT).as_posix()for p in ROOT.rglob('*')if p.is_file() and '__pycache__' not in p.parts and p!=ROOT/'FILES.csv'}
    assert len(table)==len(files) and {x['path']for x in table}==files
    for r in table:
        p=ROOT/r['path']
        assert p.resolve().is_relative_to(ROOT) and not p.is_symlink() and p.stat().st_size==int(r['bytes']) and sha(p)==r['sha256'],p
    train=Corpus(T)
    info=json.loads((T/'summary.json').read_text(encoding='utf-8'))
    assert len(train.ids)==info['inputs']==2846
    assert len({r['sound_id']for r in train.rows.values()})==info['sids']==152
    assert collections.Counter(r['grade'] for r in train.rows.values())=={'A':289,'B':2455,'C':102}
    assert len({r['pcm_full'] for r in train.rows.values()})==len(train.ids)
    assert len({r['raw_sha256']for r in train.rows.values()})==len(train.ids)
    assert {p.stem for p in (T/'original').glob('*.wav')}=={p.stem for p in (T/'audio').glob('*.wav')}==set(train.ids)
    ev=collections.defaultdict(list)
    for e in read(T/'events.csv'):
        i=e['audio_id'];r=train.rows[i]
        for k in ('start','stop'):assert int(e['raw_'+k])-int(r['start_in_raw'])==int(e['clip_'+k])
        ev[i].append([int(e['clip_start']),int(e['clip_stop'])])
    assert set(ev)==set(train.ids)
    withheld=read(E/'evidence.csv')
    assert len(withheld)==1682
    heldids={r[k] for r in withheld for k in ('audio_id','parent_id','origin_id')if r[k]}
    assert not heldids&set(train.ids)
    assert not {r['sid'] for r in withheld if r['sid']}&{r['sound_id'] for r in train.rows.values()}
    heldhash={r[k] for r in withheld for k in ('raw_file_sha256','pcm4')if r[k]}
    n_center=n_event=0
    for i,r in train.rows.items():
        assert r['raw_path']=='original/'+i+'.wav' and r['usage'] in ('core_pairs','review_required','direct_candidate','propagated_candidate')
        p=T/r['raw_path']
        assert not {r['pcm_full'],r['pcm4'],r['raw_sha256'],r['raw_pcm_sha256']}&heldhash
        with wave.open(str(p),'rb')as w:
            assert (w.getframerate(),w.getsampwidth(),w.getnchannels(),w.getnframes())==(16000,2,int(r['raw_channels']),int(r['raw_samples']))
            x=np.frombuffer(w.readframes(w.getnframes()),'<i2').reshape(-1,w.getnchannels())
            assert hashlib.sha256(x).hexdigest()==r['raw_pcm_sha256']
        a=int(r['start_in_raw']);b=int(r['stop_in_raw'])
        y=np.rint(x[a:b].mean(1)).astype('<i2')
        assert 0<=a<b<=len(x) and hashlib.sha256(y).hexdigest()==r['pcm_full']
        f,m,e=train.read(i)
        assert m.all() and np.array_equal(y,f*32768) and e.tolist()==ev[i]
        st=max(0,(len(f)-64000)//2)
        covered=st<=e[:,0].min() and e[:,1].max()<=st+64000
        fits=e[:,1].max()-e[:,0].min()<=64000
        for name,ok in [('center4',covered),('event4',fits)]:
            try:buf,mask,anns=train.read(i,name)
            except ValueError:
                assert not ok;continue
            assert ok and buf.shape==mask.shape==(64000,) and mask.sum()==min(64000,len(f))
            assert all(mask[a:b].all()for a,b in anns)
            if name=='center4':n_center+=1
            else:n_event+=1
    for start in range(0,len(train.ids),12):
        ids=train.ids[start:start+12]
        buf,mask,_=train.batch(ids)
        assert not buf[~mask].any()
        assert mask.sum(1).tolist()==[int(train.rows[i]['samples'])for i in ids]
    assert n_center==1825 and n_event==1878
    links=read(T/'label_links.csv')
    assert len(links)==2455 and {r['audio_id'] for r in links}=={i for i,r in train.rows.items() if r['grade']=='B'}
    for z in links:
        u,v=train.rows[z['audio_id']],train.rows[z['reference']]
        assert v['grade']=='A' and u['sound_id']==v['sound_id']==z['sound_id'] and u['label_reference']==z['reference']
        assert v['usage']!='review_required' or u['usage']=='review_required'
    assert len(train.propagation(include_flagged=True))==2181 and len(train.propagation())==96
    assert not {r['audio_id'] for r in train.propagation(include_flagged=True)}&{r['audio_id']for r in read(T/'label_review.csv')}
    core={i for i,r in train.rows.items()if r['v2_reviewed']=='1'}
    assert len(core)==117 and len(train.core_relations())==2973
    for r in train.core_relations():assert {r['a'],r['b']}<=core and r['relation']!='masked'
    side=[r for name in ['validation','test','diagnostics']for r in read(ROOT/'indices'/(name+'.csv'))]
    assert sorted(side,key=lambda r:r['pcm4'])==sorted(withheld,key=lambda r:r['pcm4'])
    assert len(read(E/'manifests/benchmark/trials.csv'))==49672
    print('PASS',len(files),'files,',len(train.ids),'full inputs,',len(ev),'sources,',sum(map(len,ev.values())),'annotations,',len(links),'links,',n_center,'center4,',n_event,'event4')
if __name__=='__main__':validate()

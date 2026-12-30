"""Second pass on delivered files, independent of the builder's decision logic."""
from source import *
from freeze import inventory
from exact import Scan
def guard(ids,protected,table,fields):
    stats={}
    for key in fields:
        train={table[i][key]for i in ids if i in table and table[i].get(key)}
        held={table[i][key]for i in protected if i in table and table[i].get(key)}
        cross=held&train
        if cross:raise ValueError((key,sorted(cross)[:2]))
        stats[key]=[len(train),len(held),len(cross)]
    return stats
def ancestors(ids):
    out=set(ids);todo=list(ids)
    while todo:
        x=todo.pop()
        for key in ['anchor_id','basis_center','basis_held']:
            k=G[x][key]
            if k and k not in out:todo.append(k);out.add(k)
    return out
def verify():
    if not __debug__:raise RuntimeError('Run without -O')
    assert read(OUT/'input_lock.csv')==inventory()
    z=ix(TRAIN/'train.csv')
    a=ancestors(z);b=ancestors({i for i in O if O[i]['role']!='train'})
    assert b==PROTECTED and not a&b and set(CORE)<=set(z)
    assert all(S[i]['split']=='train' and S[i]['partition']=='train' for i in set(z)-set(CORE))
    assert all(S[i]['partition'] not in ('development','real_eval','calibration') for i in a)
    assert not a&set().union(*(vals(NON,k)for k in ('audio_id','parent_id','origin_id','paired_id','background','background2')))
    assert not (vals([S[i]for i in a],'prefix')&vals(LEG,'prefix'))
    assert not (vals([G[i]for i in a],'prior_alias_17neg')&vals(LEG,'root'))
    assert not any(re.search('C3854[2-7]$',S[i]['prefix']) for i in a)
    checks={}
    groups=[('source',S,'sound_id source_group_id source_risk prefix anchor_id split_group g_block sid_block raw_sha256 pcm_sha256 clip_sha256'),
        ('prior',G,'pcm_block risk_core risk_plus original_sid original_sg original_r original_f original_g f_block basis_center'),
        ('risk',D,'risk batch r2 pcm4'),('overlay',O,'comp batch')]
    for label,t,keys in groups:checks[label]=guard(a,b,t,keys.split())
    # Perturb one protected field at a time in memory. All conflicts must be rejected.
    rejected=0
    for table,k in [(S,'sound_id'),(S,'raw_sha256'),(S,'prefix'),(S,'source_risk'),(S,'anchor_id'),(O,'batch'),(O,'comp'),(G,'basis_center'),(G,'original_sid')]:
        x=next(i for i in sorted(a) if i in table and table[i].get(k))
        y=next(i for i in sorted(b) if i in table and table[i].get(k))
        bad={x:{k:table[y][k]},y:table[y]}
        try:guard({x},{y},bad,[k])
        except ValueError:rejected+=1
    assert rejected==9
    for r in read(V2/'agents/02/graph_edges.csv')+read(V2/'agents/02/pcm_checked.csv'):
        assert not (r['a'] in a and r['b'] in b or r['a'] in b and r['b'] in a)
    near=read(AUD/'near.csv')
    risk={r['a']for r in near if int(r['phase'])or int(r['screen'])}|vals(read(AUD/'shared_pcm.csv'),'train')
    assert not (a & risk or vals([S[i]for i in a],'source_risk')&vals([S[i]for i in risk],'source_risk'))
    assert all(int(r['a']in SCOPE) and r['b']in b for r in near)
    digest_set=set()
    for h in ['raw_file_sha256','raw_pcm_sha256','wav_sha256','pcm_full','pcm4','background_sha']:digest_set|=vals(NON,h)
    for h in ['original_sha256','raw_pcm','pcm4']:digest_set|=vals(LEG,h)
    digest_set|=vals(read(V2/'manifests/streams/background.csv'),'root')
    assert not vals(z.values(),'sound_id')&vals(NON,'sid')
    for h in ['clip_sha256','raw_sha256','raw_pcm_sha256','pcm_full','pcm4']:assert not vals(z.values(),h)&digest_set
    assert not vals(read(AUD/'shared_pcm.csv'),'train')&a
    # Confirm all held manifest records, C controls, full lengths and training decisions.
    cp=ix(AUD/'disposition.csv')
    assert set(cp)==set(OLD)|set(CORE) and {i for i in cp if cp[i]['decision']=='keep'}==set(z)
    assert set(ix(AUD/'quarantine.csv'))==set(cp)-set(z)
    assert all(cp[i]['reason'] for i in cp.keys()-z.keys())
    for i,r in z.items():
        assert r['grade']==S[i]['grade'] and r['sound_id']==S[i]['sound_id'] and r['clip_sha256']==S[i]['clip_sha256'] and r['raw_sha256']==S[i]['raw_sha256']
        assert r['label_reference']==G[i]['anchor_id'] and r['cluster_center']==G[i]['basis_center'] and r['held_center']==G[i]['basis_held']
        assert int(r['samples'])==int(L[i]['clip_end'])-int(L[i]['clip_start'])
    assert sha(TRAIN/'core_relations.csv')==sha(V2/'release/train_guard/relations_full.csv')
    ev_files={p.relative_to(EVAL).as_posix():sha(p)for p in EVAL.rglob('*')if p.is_file()and '__pycache__' not in p.parts}
    dst=REL/'eval_offline'
    copied={p.relative_to(dst).as_posix():sha(p)for p in dst.rglob('*')if p.is_file()and '__pycache__' not in p.parts}
    assert ev_files==copied and len(copied)==1716
    assert all(sha(V2/'manifests/benchmark'/p.name)==sha(p)for p in (dst/'manifests/benchmark').glob('*.csv') if p.name not in ('unavailable.csv',))
    # Additional held-out samples used by the legacy clock sensitivity study, including gain controls.
    s=Scan()
    for i in sorted(a):
        for v,x in views(raw_in(i)):s.add(i,v,x)
    clock=[r for r in read(V2/'manifests/streams/r5_pool.csv') if r['partition']=='clock']
    cx=np.load(V2/'cache/clock5/sample.npy',mmap_mode='r',allow_pickle=False)
    assert len(clock)==len(cx)==1074
    for r in clock:
        x=cx[int(r['row'])]
        assert 'f32_'+digest(x)==r['key']
        s.check(r['audio_id'],np.clip(np.rint(x*32768),-32768,32767).astype('<i2'))
    assert not s.hits
    result=dict(passed=True,inventory_locks=len(read(OUT/'input_lock.csv')),train_audio=len(z),train_and_references=len(a),held_and_references=len(b),overlay_overlap=0,field_counts_train_held_overlap=checks,disjoint_field_checks=sum(map(len,checks.values())),near_pairs=len(near),near_training_hits=len(a&risk),negative_controls_rejected=rejected,clock_checked=len(clock),clock_overlap=len(s.hits),eval_matching_files=len(copied))
    save(AUD/'verification.json',result)
    print('PASS',result['disjoint_field_checks'],'disjoint fields',len(copied),'unchanged files',len(clock),'clock checks')
if __name__=='__main__':verify()

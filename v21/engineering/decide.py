"""Only inter-split risk can remove a recording from the V2.1 training side. Label quality is recorded separately."""
from source import *
class Components:
    def __init__(self,keys):self.p={i:i for i in keys}
    def key(self,i):
        while i!=self.p[i]:
            self.p[i]=self.p[self.p[i]];i=self.p[i]
        return i
    def merge(self,a,b):
        x,y=sorted((self.key(a),self.key(b)));self.p[y]=x
    def link(self,table,k):
        seen={}
        for i in sorted(self.p):
            if i in table and table[i].get(k):
                self.merge(i,seen.setdefault(table[i][k],i))
def protected_values():
    for table,cols in [(S,'sound_id source_group_id split_group source_risk g_block sid_block prefix raw_sha256 pcm_sha256 clip_sha256'),(G,'risk_plus pcm_block risk_core f_block original_sid original_sg original_r original_f original_g'),(O,'comp batch'),(D,'r2 batch')]:
        for key in cols.split():
            frozen=vals([table[i]for i in PROTECTED if i in table],key)
            if key=='prefix':frozen.update(vals(LEG,key))
            if key=='sound_id':frozen.update(vals(NON,'sid'))
            yield table,key,frozen
def protect():
    info=ix(AUD/'waves.csv')
    assert set(info)==SCOPE and all(r['identical_to_raw']=='1'for r in info.values())
    exact=json.loads((AUD/'exact.json').read_text())
    assert exact['control'] and exact['background']==17
    near=read(AUD/'near.csv')
    assert len(near)==38522 and vals(near,'a')==SCOPE and vals(near,'b')==PROTECTED
    hits=[r for r in near if int(r['screen'])or int(r['phase'])]
    write(AUD/'near_flags.csv',hits)
    ids=SCOPE|PROTECTED
    uf=Components(ids)
    for k in ('source_risk','source_group_id','pcm_sha256','raw_sha256','clip_sha256'):uf.link(S,k)
    uf.link(O,'comp');uf.link(D,'r2')
    pm=read(AUD/'shared_pcm.csv')
    assert exact['hits']==len(pm)
    risk_nodes=PROTECTED|vals(hits,'a')|vals(pm,'train')
    risk={uf.key(i)for i in risk_nodes}
    frozen_digest={r['root']for r in read(V2/'manifests/streams/background.csv')}
    for rows,fields in [(NON,'wav_sha256 pcm_full pcm4 raw_file_sha256 raw_pcm_sha256 background_sha'),(LEG,'raw_pcm original_sha256 pcm4'),(read(EVAL/'inputs.csv'),'pcm4')]:
        for k in fields.split():frozen_digest.update(vals(rows,k))
    checks=defaultdict(set)
    for table,k,frozen in protected_values():
        for i in SCOPE:
            if i in table and table[i].get(k) in frozen:checks[i].add('shared_'+k)
    for i in SCOPE:
        if uf.key(i) in risk:checks[i].add('protected_source')
        if re.search('C3854[2-7]$',S[i]['prefix']):checks[i].add('reserved_batch')
        if G[i]['prior_alias_17neg'] in vals(LEG,'root'):checks[i].add('held_17_alias')
        if {S[i]['raw_sha256'],S[i]['pcm_sha256'],S[i]['clip_sha256'],info[i]['mono_sha'],info[i]['pcm_full'],info[i]['pcm4']}&frozen_digest:checks[i].add('held_hash')
        if S[i]['grade']=='B':
            ref=S[i]['anchor_id']
            assert ref in AB and S[ref]['grade']=='A' and S[i]['sound_id']==S[ref]['sound_id']
    reasons={i:set(checks[i])for i in SCOPE}
    for i in sorted(SCOPE):
        for link in close({i})-{i}:
            if checks[link]:reasons[i].add(('anchor:' if S[i]['anchor_id']==link else 'basis:')+link)
    kept={i for i in POOL if not reasons[i]}
    assert set(CORE)<=kept
    assert all(not checks[i] for i in close(kept))
    assert all(S[i]['anchor_id'] in kept for i in kept&AB)
    trials=[]
    for i in sorted(set(OLD)|set(CORE)):
        s=S[i]
        status='keep' if i in kept else 'exclude'
        why=joined(reasons[i]) if i in POOL else 'locked_'+s['partition']
        assert bool(why)==(status=='exclude')
        trials.append(dict(audio_id=i,grade=s['grade'],sound_id=s['sound_id'],original_split=s['split'],initial_v2=s['partition'],active_v2=O.get(i,{}).get('role',''),prior_core=int(i in CORE),prefix=s['prefix'],source_risk=s['source_risk'],historical_center=G.get(i,{}).get('basis_center',''),anchor_id=s['anchor_id'],decision=status,reason=why))
    write(AUD/'disposition.csv',trials)
    write(AUD/'quarantine.csv',[r for r in trials if r['decision']=='exclude'])
    write(AUD/'source_checks.csv',[dict(audio_id=i,external_reference=int(i not in POOL),v2_batch=O.get(i,{}).get('batch',''),component=uf.key(i),basis=G[i]['basis_center'],dependency=joined(close({i})-{i}),reason=joined(reasons[i]),kept_dependency=int(i in active_dep))for active_dep in [close(kept)]for i in sorted(SCOPE)])
    report=dict(old_ab=len(OLD),old_role=Counter(S[i]['partition'] for i in OLD),available=len(POOL),old_core=len(CORE),kept=len(kept),excluded_risk=len(POOL-kept),excluded_ref_only=len([i for i in POOL-kept if not checks[i]]),excluded_held=len(set(OLD)-POOL),near_flags=len(hits),near_components=len({uf.key(r['a'])for r in hits}),by_grade=Counter(S[i]['grade']for i in kept),sids=len(vals([S[i]for i in kept],'sound_id')),active_dependencies=len(close(kept)-kept))
    save(AUD/'split.json',report)
    print(report)
    return kept
if __name__=='__main__':protect()

"""Residual fine structure and phase screen. Reuse exact pair results from the preliminary audit."""
from source import *
from contextlib import chdir
import functools
sys.path.insert(0,str(V2/'src'))
import residual as R
from recheck import classify
from signals import unit
base=V2/'agents/02'
sys.path.insert(0,str(base))
with chdir(base):import offset_check as off
off.ids.update({k:L[k]for k in SCOPE|PROTECTED})
R.D={k:dict(S[k],path='',risk=S[k]['source_risk'])for k in SCOPE|PROTECTED}
R.feat=functools.lru_cache(maxsize=412)(R.feat.__wrapped__)
pos={r['audio_id']:j for j,r in enumerate(read(P/'04_metadata/recordings.csv'))}
q,z=sorted(SCOPE),sorted(PROTECTED)
wanted=defaultdict(set)
cached={}
if (PRE/'near.csv').is_file() and '--fresh' not in sys.argv and sha(PRE/'near.csv')=='283d169de30e44fc7b9f6c80ecbe38af48b8c378f409082c5f47ff8a46479258':
    cached={(r['a'],r['b']):r for r in read(PRE/'near.csv')}
    assert len(cached)==23392
for label,table in [('descriptor',np.load(P/'work_v11/features.npy',mmap_mode='r')),('transient',np.load(P/'05_features/transient.npz')['anchors'])]:
    def vec(keys):return unit(table[[pos[i]for i in keys]].astype('f'))
    sim=vec(q)@vec(z).T
    assert np.isfinite(sim).all()
    for a,order in zip(q,np.argsort(-sim,axis=1,kind='stable')):
        for j in order[:3]:wanted[a,z[j]].add(label)
        seen=set()
        for j in order:
            part=O.get(z[j],{}).get('role','dependency')
            if part not in seen:
                wanted[a,z[j]].add('nearest_'+part+'_'+label);seen.add(part)
                if len(seen)==4:break
    for b,order in zip(z,np.argsort(-sim.T,axis=1,kind='stable')[:,:8]):
        for j in order:wanted[q[j],b].add('reverse_'+label)
    # Include every pair nominated before adding label references to both sides.
    q0=sorted(POOL-{'U053530','U053570'})
    z0=sorted(HELD)
    s=vec(q0)@vec(z0).T
    for a,w in zip(q0,np.argsort(-s,axis=1,kind='stable')[:,:3]):
        for j in w:wanted[a,z0[j]].add('prior_'+label)
    for b,w in zip(z0,np.argsort(-s.T,axis=1,kind='stable')[:,:8]):
        for j in w:wanted[q0[j],b].add('prior_reverse_'+label)
for a in q:
    for b in z:
        if S[a]['prefix']==S[b]['prefix']:wanted[a,b].add('same_prefix')
for r in read(base/'offset_risk_edges.csv')+read(base/'phase_checks.csv'):
    a,b=r['a'],r['b']
    if b in SCOPE:a,b=b,a
    if a in SCOPE and b in PROTECTED:wanted[a,b].add('historical_phase')
assert set(cached)<=set(wanted)
print('screen, historical cache',len(wanted),len(cached),flush=True)
def check(a,b):
    dt,peak=off.lag(a,b)
    ev=off.ev(a,b,dt)
    x=R.test(a,b)
    return x|classify(x)|dict(phase=int(ev['high_hit']>=4 or ev['context_run']>=3),high_hit=ev['high_hit'],context_run=ev['context_run'])
out=[]
for j,((a,b),basis) in enumerate(sorted(wanted.items())):
    r=cached.get((a,b))
    if not r or j%401==0 or int(r['phase']) or int(r['screen']):
        row=check(a,b)
        if r:
            for k in ['phase','strict','screen','context_run','high_hit']:assert int(r[k])==row[k],(a,b)
        r=row
    out.append(dict(a=a,b=b,nomination=joined(basis),**{k:r[k]for k in ('phase','strict','screen','high_hit','context_run','fit','check','env','lag_ms','hit_span_ms')}))
    if j%10000==0:print(j,flush=True)
write(AUD/'near.csv',out)
print('flags',[(r['a'],r['b'])for r in out if int(r['phase']) or int(r['screen'])][:50])

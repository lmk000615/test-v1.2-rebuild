"""Exact local PCM audit. Index nontrivial 0.1 s blocks on the candidate side, then test every sample offset on the protected side."""
from source import *
from scipy.signal import resample_poly
N=1600
MASK=(1<<24)-1
def tags(x):
    x=np.ascontiguousarray(x,dtype='<i2')
    m=len(x)-N+1
    if m<=0:return np.array([],dtype='<u8')
    def words(st):
        return np.ndarray((m,),dtype='<u8',buffer=x,offset=st*2,strides=(2,))
    v=words(0)*np.uint64(0x9e3779b185ebca87)
    v^=words(803)*np.uint64(0xc2b2ae3d27d4eb4f)
    v^=words(N-4)
    v^=v>>np.uint64(32)
    return v
class Scan:
    def __init__(self):
        self.bits=np.zeros(MASK+1,np.bool_)
        self.index=defaultdict(list);self.hits={}
        self.sizes=Counter()
    def add(self,i,v,x):
        m=len(x)//N
        if not m:return
        y=x[:m*N].reshape(m,N)
        k=tags(x)[::N]
        for j in np.flatnonzero(y.max(axis=1).astype('i4')-y.min(axis=1)>=16):
            key=int(k[j]);self.bits[key&MASK]=True
            self.index[key].append((i,v,int(j)*N,digest(y[j])))
            self.sizes['indexed']+=1
    def check(self,who,x,base=0):
        for st in range(0,len(x)-N+1,400000):
            y=x[st:st+400000+N-1]
            h=tags(y)
            possible=np.flatnonzero(self.bits[h&np.uint64(MASK)])
            for j in possible:
                ids=self.index.get(int(h[j]))
                if ids is None:continue
                block=digest(y[j:j+N])
                for i,v,l,b in ids:
                    if b==block:self.hits.setdefault((i,who),dict(train=i,other=who,channel=v,train_start=l,other_start=base+st+int(j),length=N,pcm=b))
            self.sizes['tested_offsets']+=len(h)
def control():
    rng=np.random.default_rng(12)
    s=Scan();x=rng.integers(-150,150,14400,dtype=np.int16)
    s.add('planted','m',x);z=np.zeros(402312,dtype='<i2')
    z[399992:399992+N]=x[N:2*N];s.check('offset',z)
    z[400001]+=1;s.check('changed',z)
    assert list(s.hits)==[('planted','offset')]
    return True
def audit():
    control();s=Scan()
    info=[]
    for i in sorted(SCOPE):
        raw0=raw_in(i);c=event(i);x=mono(raw0)
        a,b=int(S[i]['clip_start']),int(S[i]['clip_end'])
        identical=np.array_equal(c,x[a:b])
        for v,y in views(raw0):s.add(i,v,y)
        if not identical:s.add(i,'event',c)
        info.append(dict(audio_id=i,identical_to_raw=int(identical),duration=len(c)/16000,raw_length=len(x),mono_sha=digest(x),pcm_full=digest(c),pcm4=digest(fit4(c))))
    write(AUD/'waves.csv',info)
    print('indexed',s.sizes,'distinct event transform',sum(1-r['identical_to_raw']for r in info),flush=True)
    for i in sorted(PROTECTED):
        for v,x in views(raw_in(i)):s.check('source/'+i+'/'+v,x)
        s.check('clip/'+i,event(i))
    for r in LEG:
        z=loadwav(BASE/r['original_path'],r['original_sha256'])
        assert digest(z)==r['raw_pcm']
        for v,x in views(z):s.check('legacy/'+r['audio_id']+'/'+v,x)
    print('source checked',s.sizes,len(s.hits),flush=True)
    for j,r in enumerate(NON):
        z=loadwav(V2/r['path'],r['wav_sha256'])
        assert digest(z)==r['pcm_full'] and digest(fit4(mono(z)))==r['pcm4'],r['audio_id']
        s.check('catalogue/'+r['audio_id'],mono(z))
    for r in read(V2/'manifests/streams/events.csv'):
        x=mono(loadwav(V2/r['path'],r['sha256']))
        assert digest(x)==r['pcm16']
        s.check('stream/'+r['stream_id'],x)
    print('catalogue checked',s.sizes,len(s.hits),flush=True)
    rec=read(V2/'manifests/streams/background.csv')
    for j,r in enumerate(rec):
        p=BASE/r['path']
        assert sha(p)==r['root'],p
        with wave.open(str(p)) as w:
            assert (w.getsampwidth(),w.getnchannels(),w.getframerate())==(2,1,48000)
            for a in range(0,w.getnframes(),48000*30):
                left=max(0,a-4800)
                w.setpos(left)
                u=np.frombuffer(w.readframes(48000*30+4800+4800),'<i2')
                x=resample_poly(u.astype('f8'),1,3)
                x=np.clip(np.rint(x),-32768,32767).astype('<i2')
                s.check('background/'+r['recording'],x,left//3)
        if j%4==0:print('long',j+1,len(s.hits),flush=True)
    write(AUD/'shared_pcm.csv',s.hits.values(),['train','other','channel','train_start','other_start','length','pcm'])
    save(AUD/'exact.json',dict(s.sizes,train=len(SCOPE),held=len(PROTECTED),other17=len(LEG),catalogue=len(NON),stream_events=117,background=len(rec),hits=len(s.hits),control=control(),block_samples=N))
    print('finished',s.sizes,len(s.hits),flush=True)
if __name__=='__main__':audit()

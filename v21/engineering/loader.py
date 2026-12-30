"""Standalone V2.1 reader. No model code, no network, no evaluation files."""
from pathlib import Path
import csv, wave, io, hashlib, json
import numpy as np
DEFAULT=Path(__file__).resolve().parent
def _rows(path):
    with path.open('r',encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def _check(b,sha,where):
    if hashlib.sha256(b).hexdigest()!=sha:raise ValueError('hash mismatch '+str(where))
class Corpus:
    def __init__(self,root=DEFAULT):
        self.root=Path(root).resolve()
        z=_rows(self.root/'train.csv')
        self.rows={r['audio_id']:r for r in z}
        if len(z)!=len(self.rows) or any(r['partition']!='train' for r in z):raise ValueError('manifest')
        self.ids=tuple(self.rows)
    def read(self,i,view='full'):
        """Return float32 waveform, valid-sample mask and [start,stop) event intervals in this view."""
        r=self.rows[i]
        if view not in ('full','center4','event4'):raise ValueError(view)
        if r['path']!='audio/'+i+'.wav' or not i.isalnum():raise ValueError('unexpected path')
        path=self.root/r['path']
        if not path.resolve().is_relative_to(self.root):raise ValueError(path)
        b=path.read_bytes();_check(b,r['clip_sha256'],i)
        with wave.open(io.BytesIO(b),'rb') as w:
            if (w.getnchannels(),w.getframerate(),w.getsampwidth(),w.getnframes())!=(1,16000,2,int(r['samples'])):raise ValueError(i)
            x=np.frombuffer(w.readframes(w.getnframes()),'<i2')
        _check(x,r['pcm_full'],i)
        spans=np.asarray(json.loads(r['spans']),dtype=np.int64)
        valid=np.ones(len(x),dtype=bool)
        if view!='full':
            if r['four_second_view']=='long_only' or view=='center4' and r['four_second_view']!='center_ok':
                raise ValueError(i+' has incomplete annotations in '+view)
            if len(x)<64000:
                n=64000-len(x);left=n//2
                x=np.pad(x,(left,n-left));valid=np.pad(valid,(left,n-left));spans+=left
            else:
                start=(len(x)-64000)//2 if view=='center4' else int(r['optional_start'])
                x=x[start:start+64000];valid=valid[start:start+64000];spans-=start
            if view=='center4':_check(x,r['pcm4'],i)
        if not (np.all(spans[:,0]>=0) and np.all(spans[:,1]<=len(x)) and np.all(spans[:,1]>spans[:,0])):raise ValueError('annotation '+i)
        return x.astype(np.float32)/32768,valid,spans
    def batch(self,ids):
        """Batch right padding is reversible and True marks real audio."""
        items=[self.read(i)for i in ids]
        if not items:raise ValueError('empty batch')
        x=np.zeros((len(items),max(len(t[0]) for t in items)),np.float32)
        valid=np.zeros_like(x,dtype=bool)
        for j,(y,m,_) in enumerate(items):x[j,:len(y)]=y;valid[j,:len(y)]=m
        return x,valid,[t[2] for t in items]
    def core_relations(self):
        return [r for r in _rows(self.root/'core_relations.csv') if r['allowed']=='1']
    def propagation(self,*,include_flagged=False):
        """Historical links, never automatic ground truth. Explicit review holds are excluded."""
        return [r for r in _rows(self.root/'label_links.csv') if r['usage']=='propagated_candidate' and (include_flagged or not r['warnings'])]
if __name__=='__main__':
    c=Corpus()
    for i in ('U053530','U053570'):
        x,m,e=c.read(i)
        print(i,len(x)/16000,'seconds',e.tolist())
    print(len(c.ids),'full clips',len(c.core_relations()),'permitted core relationships',len(c.propagation(include_flagged=True)),'candidate propagation links')

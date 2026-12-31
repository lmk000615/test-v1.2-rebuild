"""Per-model GPU worker. launch.py is the supported entry point."""
import argparse,csv,json,math,os,random,sys,time,wave,hashlib
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from restore import HERE,index,require,rows,sha

WINDOW=64000
def read_json(p):return json.loads(p.read_text('utf8'))
def atomic(p,writer):
    p.parent.mkdir(exist_ok=True,parents=True)
    tmp=p.with_name(p.name+'.partial')
    with tmp.open('wb') as fh:writer(fh)
    os.replace(tmp,p)
def log(p,info):
    atomic(p,lambda f:f.write(json.dumps(info,ensure_ascii=False,indent=2,allow_nan=False).encode()))
def starts(n):
    require(n>0,'empty event')
    if n<=WINDOW:return [0]
    # Equally spaced, include the tail, overlap at least 25% for long events.
    count=math.ceil((n-WINDOW)/(WINDOW*.75))
    return [round(j*(n-WINDOW)/count) for j in range(count+1)]
def layout(n,frames):
    offsets=starts(n); bands=[]
    for j,s in enumerate(offsets):
        a=0 if j==0 else (s+offsets[j-1]+WINDOW)/2
        b=n if j==len(offsets)-1 else (s+offsets[j+1]+WINDOW)/2
        edges=s+np.arange(frames+1,dtype=np.float64)*WINDOW/frames
        left=np.maximum(edges[:-1],a); right=np.minimum(edges[1:],b)
        intervals=[(0,n)]+[(n*k/3,n*(k+1)/3) for k in range(3)]
        w=np.stack([np.clip(np.minimum(right,h)-np.maximum(left,l),0,None)/(h-l) for l,h in intervals])
        bands.append(w)
    mat=np.concatenate(bands,axis=1)
    require(np.allclose(mat.sum(1),1,atol=1e-6),'window coverage')
    return offsets,mat.astype('f')
def read_pcm(path):
    with wave.open(str(path),'rb') as w:
        return np.frombuffer(w.readframes(w.getnframes()),'<i2').astype('f')/32768.
def descriptors(paths,encode,dev,model,batch):
    spans=[];chunks=[];mats=[]
    for p in paths:
        y=read_pcm(p)
        offsets,w=layout(len(y),model['frames4'])
        for start in offsets:
            x=y[start:start+WINDOW]
            chunks.append(np.pad(x,(0,WINDOW-len(x))))
        spans.append(len(offsets)*model['frames4']);mats.append(w)
    ys=torch.from_numpy(np.stack(chunks)).to(dev)
    z=torch.cat([encode(b).float() for b in ys.split(batch)])
    require(list(z.shape)==[len(chunks),model['frames4'],model['dim']],(model['id'],z.shape))
    result=torch.stack([torch.from_numpy(m).to(dev)@x for m,x in zip(mats,z.flatten(0,1).split(spans))])
    require(bool(torch.isfinite(result).all()) and bool((result.norm(dim=-1)>1e-9).all()),'invalid descriptor')
    return F.normalize(result,dim=-1)
def collect(data,train):
    records=rows(data/'train.csv')+rows(data/'negative.csv') if train else rows(data/'eval/catalog.csv')
    root=data if train else data/'eval'
    return {r['audio_id']:root/r['path'] for r in records}
def cache(root,data,train,encode,dev,model,batch):
    mapping=collect(data,train)
    base=root/'cache'/('train' if train else 'eval')
    parts=[];names=list(mapping)
    for j in range(0,len(names),64):
        keys=names[j:j+64];p=base/f'{j:05d}.npy';check=p.with_suffix('.json')
        if not (p.exists() and check.exists() and read_json(check)==dict(keys=keys,hash=sha(p))):
            require(encode is not None,f'missing/corrupt cache {p}. Cache unavailable. Use a new external --work and rebuild baselines.')
            with torch.no_grad():
                arrays=[]
                for q in range(0,len(keys),8):
                    paths=[mapping[k] for k in keys[q:q+8]]
                    arrays.append(descriptors(paths,encode,dev,model,batch).cpu().numpy())
                x=np.concatenate(arrays)
            atomic(p,lambda f:np.save(f,x,allow_pickle=False))
            log(check,dict(keys=keys,hash=sha(p)))
            print('cache',model['id'],base.name,j+len(keys),'/',len(names),flush=True)
        parts.append(np.load(p,allow_pickle=False))
    data=torch.from_numpy(np.concatenate(parts))
    require(tuple(data.shape)==(len(names),4,model['dim']),'bad cache')
    return names,data
def representation(x):
    # Squared cosine mass 70% whole event, 10% per ordered third.
    z=F.normalize(x,dim=-1)
    return (z*z.new_tensor([.7,.1,.1,.1]).sqrt()[None,:,None]).flatten(1)
class Adapter(nn.Module):
    def __init__(self,dim,rank):
        super().__init__()
        self.down=nn.Linear(dim,rank,bias=False)
        self.up=nn.Linear(rank,dim,bias=False)
        nn.init.zeros_(self.up.weight)
    def forward(self,x):
        # Normalized input has norm one. Scale in and out to match coordinates.
        s=x.shape[-1]**.5
        delta=self.up(F.gelu(self.down(x*s)))/s
        return representation(x+delta)
def objective(z,ref):
    a,b,c,d=z.reshape(-1,4,z.shape[-1]).unbind(1)
    pos=(a*b).sum(-1);neg=(c*d).sum(-1)
    # The two pairs have independent anchors. Never use other in-batch negatives.
    loss=F.softplus((neg-pos+.12)*10).mean()/10+.10*(1-(ref*z).sum(-1)).mean()
    return loss,pos.mean(),neg.mean()
def pair_stream(corpus,batch,step,total,mode):
    hard=0 if mode=='nohard' else (.05 if step<=total//4 else .12)
    return [x for _ in range(batch) for x in corpus.sample(hard=hard,background=.10,match_length=True)]
def freeze_info(a,model,plan):
    names=['adapt.py','encoders.py','models.json','plans.json','score.py','weights.py','launch.py','tail.py']
    return dict(model=model['id'],checkpoint=model['sha256'],inventory=index()['inventory'],
                code={p:sha(HERE/p) for p in names},plan=plan,encode_batch=a.batch,
                torch=str(torch.__version__),numpy=np.__version__,gpu=torch.cuda.get_device_name(a.device))
def embeddings(names,x,head,dev):
    with torch.no_grad():
        v=torch.cat([head(b.to(dev)).cpu() for b in x.split(128)]).numpy()
    return dict(zip(names,v))
def run(a):
    from score import evaluate
    from encoders import load
    model=next(x for x in read_json(HERE/'models.json') if x['id']==a.id)
    plan=next(x for x in read_json(HERE/'plans.json') if x['id']==a.id)
    root=a.runs/str(a.id);pre=root/'pre';dev=a.device
    require(torch.cuda.is_available() and dev.startswith('cuda'),'CUDA required. No automatic CPU substitution.')
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.set_num_threads(1)
    info=freeze_info(a,model,plan);stamp=root/'run.json'
    if stamp.exists():require(read_json(stamp)==info,'run changed, choose a new --runs directory')
    else:log(stamp,info)
    if a.phase=='before':
        if (pre/'done.json').exists():
            require(read_json(pre/'done.json')['summary']==sha(pre/'summary.json'),'changed baseline')
            return
        t=time.perf_counter()
        torch.manual_seed(0);random.seed(0);np.random.seed(0)
        backbone,encode=load(a.id,dev,a.runtime)
        total=sum(p.numel() for p in backbone.parameters())
        train_paths=list(collect(a.data,True).values())
        with torch.no_grad():
            ref=descriptors(train_paths[:2],encode,dev,model,1)
            if a.batch>1:
                mixed=descriptors(train_paths[:2],encode,dev,model,a.batch)
                require(torch.allclose(ref,mixed,atol=2e-5,rtol=2e-4),'Batch-dependent encoder. Start a new run with --batch 1.')
        names,x=cache(root,a.data,False,encode,dev,model,a.batch)
        pre.mkdir(exist_ok=True,parents=True)
        evaluate(a.data,embeddings(names,x,representation,dev),pre)
        cache(root,a.data,True,encode,dev,model,a.batch)
        log(pre/'done.json',dict(summary=sha(pre/'summary.json'),parameters=total,
             elapsed=time.perf_counter()-t,peak_bytes=torch.cuda.max_memory_allocated(dev)))
        return
    require(a.phase=='after','bad phase')
    for i in range(1,12):
        base=a.runs/str(i)/'pre'
        require(read_json(base/'done.json')['summary']==sha(base/'summary.json'),f'baseline {i}')
    train_names,train_x=cache(root,a.data,True,None,dev,model,a.batch)
    loc={k:i for i,k in enumerate(train_names)}
    sys.path.insert(0,str(a.data))
    from dataset import Corpus
    if a.mode=="tail":
        from tail import run_tail
        return run_tail(a,plan,model,root,pre,train_x,loc)
    for seed in a.seeds:
        out=(root if a.mode=='main' else root/a.mode)/f's{seed}'
        post=out/'post';post.mkdir(parents=True,exist_ok=True)
        if (post/'done.json').exists():
            done=read_json(post/'done.json')
            require(done['summary']==sha(post/'summary.json') and done['weights']==sha(out/'adapter.pt'),'modified post')
            continue
        t=time.perf_counter()
        torch.manual_seed(seed);np.random.seed(seed);random.seed(seed)
        corpus=Corpus(seed=seed,originals=a.mode=='roots')
        head=Adapter(model['dim'],plan['rank']).to(dev)
        opt=torch.optim.AdamW(head.parameters(),lr=plan['lr'],weight_decay=.01)
        steps=plan['steps'];warm=math.ceil(steps*.1)
        with (out/'history.csv').open('w',newline='',encoding='utf8') as f:
            w=csv.writer(f);w.writerow('step loss positive negative lr elapsed_sec'.split())
            for step in range(1,steps+1):
                lr=plan['lr']*(step/warm if step<=warm else .5*(1+math.cos(math.pi*(step-warm)/(steps-warm))))
                opt.param_groups[0]['lr']=lr
                ids=pair_stream(corpus,16,step,steps,a.mode)
                x=train_x[[loc[k] for k in ids]].to(dev)
                opt.zero_grad(set_to_none=True)
                loss,p,n=objective(head(x),representation(x))
                loss.backward()
                nn.utils.clip_grad_norm_(head.parameters(),1.,error_if_nonfinite=True)
                opt.step()
                w.writerow([step,loss.item(),p.item(),n.item(),lr,time.perf_counter()-t])
                if step%40==0:print(a.id,a.mode,seed,step,float(loss.detach()),flush=True);f.flush()
        head.eval().cpu()
        state=dict(weights=head.state_dict(),id=a.id,seed=seed,mode=a.mode,plan=plan,baseline=sha(pre/'summary.json'),inventory=info['inventory'])
        atomic(out/'adapter.pt',lambda f:torch.save(state,f))
        loaded=torch.load(out/'adapter.pt',weights_only=True,map_location='cpu')
        head.load_state_dict(loaded['weights'],strict=True);head.to(dev)
        names,ev=cache(root,a.data,False,None,dev,model,a.batch)
        evaluate(a.data,embeddings(names,ev,head,dev),post,baseline=pre)
        del ev
        log(post/'done.json',dict(summary=sha(post/'summary.json'),weights=sha(out/'adapter.pt'),
            parameters=sum(p.numel() for p in head.parameters()),elapsed=time.perf_counter()-t))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('runtime','data','runs'):p.add_argument('--'+k,required=True,type=Path)
    p.add_argument('--id',type=int,required=True)
    p.add_argument('--batch',type=int,default=1)
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--seeds',nargs='+',type=int,required=True)
    p.add_argument('--mode',choices=['main','nohard','roots','tail'],default='main')
    p.add_argument('--phase',choices=['before','after'],required=True)
    run(p.parse_args())

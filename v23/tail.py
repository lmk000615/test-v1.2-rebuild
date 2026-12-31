"""Optional, pre-registered last-layer LoRA follow-up. Use via launch.py."""
import csv,math,random,time
import numpy as np
import torch
from torch import nn
from torch.nn.utils import parametrize
from restore import require,sha

class Update(nn.Module):
    def __init__(self,weight,rank=4):
        super().__init__()
        self.a=nn.Parameter(weight.new_empty(rank,weight.shape[1]))
        self.b=nn.Parameter(weight.new_zeros(weight.shape[0],rank))
        nn.init.kaiming_uniform_(self.a,a=math.sqrt(5))
    def forward(self,base):
        return base+(self.b@self.a)  # alpha = rank

def attach(model,suffix):
    matches=[(n,m) for n,m in model.named_modules() if n==suffix or n.endswith('.'+suffix)]
    require(len(matches)==1,(suffix,[n for n,m in matches]))
    name,layer=matches[0]
    require(isinstance(layer,nn.Linear) and not layer.weight.requires_grad,name)
    lora=Update(layer.weight)
    parametrize.register_parametrization(layer,'weight',lora)
    return name,lora

def run_tail(a,plan,model,root,pre,train_x,loc):
    from adapt import read_json,collect,Adapter,objective,descriptors,pair_stream,representation,atomic,log
    from dataset import Corpus
    from score import evaluate
    from encoders import load
    device=a.device
    train=collect(a.data,True);ev=collect(a.data,False)
    # A single encoder import per worker. Only the two low-rank matrices reset.
    backbone,encode=load(a.id,device,a.runtime)
    name,lora=attach(backbone,plan['suffix'])
    for seed in a.seeds:
        baseline=root/f's{seed}/adapter.pt'
        require(sha(baseline)==read_json(baseline.parent/'post/done.json')['weights'],'missing primary adapter')
        out=root/'tail'/f's{seed}'
        post=out/'post';post.mkdir(parents=True,exist_ok=True)
        if (post/'done.json').exists():
            decision=read_json(post/'done.json')
            require(decision['summary']==sha(post/'summary.json') and decision['weights']==sha(out/'lora.pt')
                    and decision['parent']==sha(baseline),'stale tail result')
            continue
        torch.manual_seed(seed);np.random.seed(seed);random.seed(seed)
        corpus=Corpus(seed=seed+1000)
        with torch.no_grad():
            nn.init.kaiming_uniform_(lora.a,a=math.sqrt(5));lora.b.zero_()
        state=torch.load(baseline,weights_only=True,map_location='cpu')
        head=Adapter(model['dim'],plan['rank'])
        head.load_state_dict(state['weights'],strict=True)
        head.eval().requires_grad_(False).to(device)
        backbone.eval()
        params=list(lora.parameters())
        require(sum(p.numel() for p in params)==sum(p.numel() for p in backbone.parameters() if p.requires_grad),'unexpected unfrozen weights')
        opt=torch.optim.AdamW(params,lr=.0001,weight_decay=.01)
        steps=60;t=time.perf_counter()
        with (out/'history.csv').open('w',newline='',encoding='utf8') as f:
            w=csv.writer(f);w.writerow('step loss positive negative lr elapsed_sec'.split())
            for step in range(1,steps+1):
                lr=.0001*(step/6 if step<=6 else .5*(1+math.cos(math.pi*(step-6)/54)))
                opt.param_groups[0]['lr']=lr
                opt.zero_grad(set_to_none=True)
                stats=[]
                for j in range(4):
                    ids=pair_stream(corpus,1,step,steps,'main')
                    ref=train_x[[loc[k] for k in ids]].to(device)
                    x=descriptors([train[k] for k in ids],encode,device,model,a.batch)
                    if step==1:
                        require(torch.allclose(ref,x.detach(),atol=2e-5,rtol=2e-4),'zero-LoRA drift')
                    loss,p,n=objective(head(x),representation(ref))
                    require(loss.requires_grad,'upstream disabled gradients')
                    (loss/4).backward()
                    stats.append([loss.item(),p.item(),n.item()])
                norm=nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
                if step==1:require(norm.item()>0,'no gradient to chosen layer')
                opt.step()
                w.writerow([step,*np.mean(stats,axis=0),lr,time.perf_counter()-t]);f.flush()
                if step%10==0:print(a.id,'tail',seed,step,flush=True)
        state=dict(weights=lora.state_dict(),seed=seed,module=name,rank=4,alpha=4,parent=sha(baseline))
        atomic(out/'lora.pt',lambda f:torch.save(state,f))
        lora.load_state_dict(torch.load(out/'lora.pt',map_location=device,weights_only=True)['weights'])
        vectors={};keys=list(ev)
        with torch.no_grad():
            for j in range(0,len(keys),8):
                ids=keys[j:j+8]
                x=descriptors([ev[k] for k in ids],encode,device,model,a.batch)
                vectors.update(zip(ids,head(x).cpu().numpy()))
        evaluate(a.data,vectors,post,baseline=pre)
        log(post/'done.json',dict(summary=sha(post/'summary.json'),weights=sha(out/'lora.pt'),parent=sha(baseline),
                                 parameters=sum(p.numel() for p in params),elapsed=time.perf_counter()-t))

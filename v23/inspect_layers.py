"""Inspect exact checkpoint shapes on CPU. No forward pass or optimizer."""
import argparse,csv,math,sys
from pathlib import Path
import torch
from encoders import load
from weights import INDEX,parse_ids
from tail import attach
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runtime',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--ids',type=parse_ids,default=list(INDEX))
    a=p.parse_args()
    import json
    plans=json.loads(Path(__file__).with_name('plans.json').read_text('utf8'))
    with a.out.open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.writer(f)
        writer.writerow('model_id name tensor dimensions elements first_round tail_layer'.split())
        for i in a.ids:
            model,func=load(i,'cpu',a.runtime)
            params=list(model.named_parameters())
            name,_=attach(model,plans[i-1]['suffix'])
            for k,v in params:
                writer.writerow([i,INDEX[i]['name'],k,'×'.join(map(str,v.shape)),v.numel(),'frozen',int(k==name+'.weight')])
            print(i,sum(p.numel() for k,p in params),name,flush=True)
            del model,func,params
if __name__=='__main__':main()

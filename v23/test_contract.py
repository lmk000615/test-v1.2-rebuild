"""No checkpoint, corpus, optimizer, microphone or network required."""
import unittest
from pathlib import Path
import torch
import numpy as np
import json
from adapt import layout,representation,Adapter,objective,read_json
from tail import attach
from restore import HERE,sha,index,unlock,seal

class Contracts(unittest.TestCase):
    def test_part_checks(self):
        m=index()
        self.assertEqual(sum(r['bytes']-28 for r in m['parts']),m['zip_bytes'])
        for r in m['parts']:self.assertEqual(sha(HERE/'pack'/r['file']),r['sha256'])
        key=bytes(32)
        self.assertEqual(unlock(key,seal(key,b'a',b'b'),b'b'),b'a')
    def test_coverage(self):
        for n in [1,50,3201,63999,64000,64001,127999,128000,190240,192000,360120]:
            for t in (25,51,100):
                starts,w=layout(n,t)
                self.assertEqual(starts[0],0)
                self.assertEqual(starts[-1],max(0,n-64000))
                self.assertEqual(w.shape,(4,t*len(starts)))
                self.assertTrue(np.all(w>=0))
                np.testing.assert_allclose(w[0],w[1:].mean(0),atol=1e-6)
    def test_map(self):
        plans=read_json(HERE/'plans.json')
        models=read_json(HERE/'models.json')
        self.assertEqual([m['id'] for m in models],list(range(1,12)))
        self.assertEqual([m['id'] for m in plans],list(range(1,12)))
        for p,m in zip(plans,models):
            d=m['dim'];rank=p['rank']
            head=Adapter(d,rank)
            self.assertEqual(sum(t.numel() for t in head.parameters()),2*d*rank)
            x=torch.nn.functional.normalize(torch.randn(4,4,d),dim=-1)
            with torch.no_grad():
                z=representation(x)
                torch.testing.assert_close(head(x),z)
                torch.testing.assert_close(z.norm(dim=-1),torch.ones(4))
                good=z[[0,0,0,1]];bad=z[[0,1,0,0]]
                self.assertLess(objective(good,good)[0],objective(bad,bad)[0])
    def test_target(self):
        m=torch.nn.Module()
        m.audio_head=torch.nn.ModuleDict({'proj':torch.nn.Linear(6,4)})
        m.text_audio_head=torch.nn.ModuleDict({'proj':torch.nn.Linear(6,4)})
        m.requires_grad_(False)
        w=m.audio_head.proj.weight.detach().clone()
        name,delta=attach(m,'audio_head.proj')
        self.assertEqual(name,'audio_head.proj')
        torch.testing.assert_close(w,m.audio_head.proj.weight)
        self.assertEqual(sum(p.numel() for p in delta.parameters()),40)
if __name__=='__main__':unittest.main()

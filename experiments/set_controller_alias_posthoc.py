"""Post hoc read for hop controller v1: one-hop exactness when relation a is applied to relation q's domain on the
d = 384 executor (operator aliasing outside each relation's trained domain). Read-only; prints a table per seed.

  PYTHONPATH=. .venv/bin/python experiments/set_controller_alias_posthoc.py
"""
import numpy as np, torch
from experiments import set_controller as C
from experiments import set_scaling as SS
for seed in C.SEEDS:
    ex=C.Executor(seed); fx=ex.fx
    tab={}
    for q in C.STRUCT:
        starts=fx.members(C.DOM[q]); B=len(starts)
        S=torch.zeros(B,fx.n,dtype=torch.bool); S[torch.arange(B),torch.tensor(starts)]=True
        y=np.stack([C.truth(fx,'repeat',q,1,s)[0] for s in starts])
        row={}
        for a in C.RELS:
            p=ex.hop(S,torch.full((B,),C.RELS.index(a))).numpy()
            row[a]=round(float((p==y).all(1).mean()),3)
        tab[q]=row
    print(seed)
    print('q\\a      '+' '.join('%8s'%a for a in C.RELS))
    for q in C.STRUCT: print('%-8s '%q+' '.join('%8.2f'%tab[q][a] for a in C.RELS))

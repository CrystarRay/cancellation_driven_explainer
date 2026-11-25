"""Exhaustive six-address subgame to compare frozen-credit semantics and group effects."""
import argparse
import itertools
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from measure import Oracle, author_score, shap_score
from native_h1 import get_context

ROOT=Path(__file__).resolve().parents[1]


def evaluate(split, seed):
    if split=='test':
        assert (ROOT/'locks/release.json').exists()
    panels=json.loads((ROOT/'locks/panels.json').read_text())
    panel=next(p for p in panels if p['split']==split and p['panel']=='cross')
    fn=get_context(seed,panel['query'],panel['events'])
    # First three changing addresses in the fixed order per donor, before inspecting any logits.
    original=fn.x.numpy(); ref=fn.ref.numpy()
    cols=[]
    for j in (0,1):
        block=panel['columns'][8*j:8*j+8]
        cols.extend([i for i in block if original[i]!=ref[i]][:3])
    assert len(cols)==6
    op=Oracle(fn,cols)
    bits=((np.arange(64)[:,None]>>np.arange(6))&1).astype(bool)
    x=np.tile(op.r,(64,1)); x[:,cols]=np.where(bits,op.x[cols],op.r[cols])
    table=op.val(x)
    estimates={'shapley':shap_score(op,panel)[cols],'owen':author_score(op,panel)[cols]}
    exact={}
    subs=[(0,1,2),(3,4,5)]
    for game in ('shapley','owen'):
        if game=='shapley':
            perms=itertools.permutations(range(6))
        else:
            perms=(left+right for a,b in (subs,subs[::-1]) for left in itertools.permutations(a) for right in itertools.permutations(b))
        credits=np.zeros(6);n=0
        for perm in perms:
            k=0;n+=1
            for a in perm:
                kk=k|(1<<a); credits[a]+=table[kk]-table[k];k=kk
        exact[game]=credits/n
    masks=np.arange(1,64)
    truth=table[-1]-table[63^masks]
    rows=[]
    for n in exact:
        summed=bits[masks]@exact[n]
        rows.append(dict(query=panel['query'],seed=seed,split=split,method=n,max_exact_credit_error=np.max(abs(estimates[n]-exact[n])),
                         completeness_error=abs(estimates[n].sum()-(table[-1]-table[0])),joint_signed_error=summed.mean()-truth.mean(),
                         joint_mae=abs(summed-truth).mean(),joint_l1_ratio=abs(summed-truth).sum()/max(1e-6,abs(truth).sum()),
                         native_rows=op.rows))
    out=ROOT/'audit'/f'coalition_{split}_{seed}'
    pd.DataFrame(rows).to_csv(out.with_suffix('.csv'),index=False)
    np.savez_compressed(out.with_suffix('.npz'),columns=cols,events=panel['events'],logits=table,
                        exact_owen=exact['owen'],actual_owen=estimates['owen'],exact_flat=exact['shapley'],actual_flat=estimates['shapley'])
    assert rows[0]['max_exact_credit_error']<1e-9
    print(rows,flush=True)


if __name__=='__main__':
    import sys
    torch.set_num_threads(1)
    evaluate(sys.argv[1],int(sys.argv[2]))

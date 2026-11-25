"""Independent full donor-batch replay for sealed predictions at three fixed test locations."""
import json
import numpy as np
import pandas as pd
import torch
from contexts import ROOT,FEX3,m3

METHODS=('agop_secant','temporal_owen','ig16')
def run():
    cases=pd.read_csv(ROOT/'cohort.csv').query("split=='test'").sort_values('batch')
    assert len(list((ROOT/'runs/test').glob('seed*/*/evaluated.json')))==3*len(cases)
    df=cases.iloc[[0,5,11]]
    data=m3.Dataset();groups=data.train_batches+data.val_batches+data.batches(data.test)
    nf=data.finder(pd.concat([data.train,data.val,data.test]));rows=[];secants=[]
    for seed in (11,29,47):
        net,ck=m3.model(data,seed,1985,'cpu');net.set_neighbor_finder(nf)
        start=torch.load(FEX3/f'contexts/seed{seed}/dev_state.pt',map_location='cpu',weights_only=True)
        mem,last,index=start['mem'],start['last'],start['batch'];assert start['checkpoint']==ck['sha256']
        for q in df.to_dict('records'):
            b=q['batch'];events=[q['source_message'],q['destination_message']]
            for batch in groups[index:b-1]:mem,last=m3.replay_step(net,mem,last,batch)
            pre,previous=mem,last
            mem,last=m3.replay_step(net,pre,previous,groups[b-1]);index=b
            root=ROOT/f"runs/test/seed{seed}/{q['query']}"
            cuts=pd.read_csv(root/'fidelity.csv').set_index(['method','k'])
            locked=json.loads((root/'selections.json').read_text())
            unhashed=m3.digest(root/'selections.json');assert unhashed==json.loads((root/'lock.json').read_text())['selections']
            source=net.edge_raw_features[events].clone()
            ref=m3.event_reference(seed).repeat(2)
            xobs=source.flatten()
            game=[]
            for order in ((0,0),(1,0),(0,1),(1,1)):
                state=torch.where(torch.tensor(order,dtype=torch.bool).repeat_interleave(172),xobs,ref)
                try:
                    net.edge_raw_features[events]=state.reshape(2,172)
                    cf,_=m3.replay_step(net,pre,previous,groups[b-1])
                    game.append(m3.native(net,cf,q))
                finally:net.edge_raw_features[events]=source
            y00,y10,y01,y11=game
            total=np.array([(y10-y00+y11-y01)/2,(y01-y00+y11-y10)/2])
            with np.load(root/'scores.npz') as a:
                mid=a['original_midpoint'].reshape(2,-1);scores=a['original_agop_secant'].reshape(2,-1)
            with np.load(ROOT.parent/f'tgn_feature_discovery_fex2/raw/seed{seed}/geometry.npz') as a:
                raw=a['agop_matrix'];matrix=172*raw/np.trace(raw)+1e-6*np.eye(172)
            delta=(xobs-ref).numpy().reshape(2,-1)
            recomputed=[]
            for h in (0,1):
                d=delta[h];metric=matrix@d
                recomputed.append(mid[h]+(total[h]-mid[h].sum())*d*metric/(d@metric))
            err=np.max(abs(scores-recomputed));sum_err=np.max(abs(total-scores.sum(1)))
            assert max(err,sum_err)<1e-9
            secants.append(dict(query=q['query'],seed=seed,coordinate_max_error=err,group_total_max_error=sum_err))
            for s in locked:
                if s['state']!='original' or s['method'] not in METHODS or s['k']!=8:continue
                ids=s['indices'];obs=cuts.loc[s['method'],8]
                for how in ('removed','retained'):
                    x=source.flatten().clone() if how=='removed' else ref.clone()
                    x[ids]=ref[ids] if how=='removed' else source.flatten()[ids]
                    try:
                        net.edge_raw_features[events]=x.reshape(2,172)
                        cf,_=m3.replay_step(net,pre,previous,groups[b-1])
                        measured=m3.native(net,cf,q)
                    finally:net.edge_raw_features[events]=source
                    error=abs(measured-obs[how])
                    assert error<=1e-8
                    rows.append(dict(seed=seed,query=q['query'],method=s['method'],k=8,intervention=how,native_direct_logit=measured,compact_logit=obs[how],abs_error=error))
        assert m3.parameter_hash(net)==ck['parameter_hash']
    assert len(rows)==54
    df=pd.DataFrame(rows);df.to_csv(ROOT/'audit/full_native_selected_replay.csv',index=False)
    pd.DataFrame(secants).to_csv(ROOT/'audit/full_native_secant_scores.csv',index=False)
    print(df.groupby('seed').abs_error.agg(['count','max']))
if __name__=='__main__':
    with torch.no_grad():run()

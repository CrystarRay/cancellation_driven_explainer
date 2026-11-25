"""Replay one attribution on each author's supported host, outside the common game."""
import json,os,sys,time
from pathlib import Path
import numpy as np
import torch
import random
dest=Path(__file__).resolve().parents[1]
torch.set_num_threads(1)
start=time.perf_counter()
archive=Path(os.environ.get('P_SOTA_ARCHIVE','/home/chenruizhang/projects/new_direction_for_tgnn/explore_outputs/tgnn_sota_comparison'))
def mem():
    host=Path(os.environ.get('P_MEM_ARCHIVE','/home/chenruizhang/.paseo/worktrees/1i2uat4y/old-camel/explore_outputs/agop_mem_native_v1'))
    sys.path.insert(0,str(host))
    from native import Host,native_attribute,sha
    plan=json.loads((host/'CASES.json').read_text());cases=plan['cases'];h=Host(host/'frozen_model.pth',stop=plan['stop'])
    ds=({},{},{});dirty=None
    with torch.no_grad():
        for i in range(0,h.stop,100):
            b=h.events.iloc[i:i+100];track=i>=plan['trace_start']
            h.message_step(b,ds if track else None,record_nodes=dirty if i>plan['trace_start'] else None)
            dirty=set(map(int,np.r_[b.u.to_numpy(),b.i.to_numpy()]))
        full=h.model.memory.backup_memory();h.model.forbidden_memory_update=True
        u,v,t,e=[np.array([c[k] for c in cases]) for k in ('source','destination','timestamp','event')]
        emb=h.model.compute_temporal_embeddings(u,v,v.copy(),t,e,*ds,n_neighbors=10)
        h.model.memory.restore_memory(full)
        z,score,checks=native_attribute(h,cases[0],ds,emb,cases,0)
        old=json.loads((host/'native'/f"{cases[0]['id']}.json").read_text())
        diff=max(abs(val-old['contributions'][str(k)]) for k,val in score.items())
        assert diff<1e-6 and abs(z-old['logit'])<1e-6
        return dict(query=cases[0],checkpoint=sha(host/'frozen_model.pth'),logit=z,contributions=score,checks=checks,archive_error=diff)
def shapley():
    sys.path.insert(0,str(archive/'native_framework'))
    from host import load_host,verify_host,sha256
    ck=archive/'runs/native_wiki_train/Saved_models/wikipedia/TGAT/TGAT_seed0.pkl'
    meta=json.loads((archive/'runs/native_wiki_train/training_manifest.json').read_text())
    n,c=load_host('Wikipedia','cpu',ck,Path(meta['data']['folder']))
    random.seed(42);np.random.seed(42);torch.manual_seed(42)
    model,full,train,_,_,fs,ts,rs=n.load_model_and_data()
    exp=n.make_explainer('shapley_feature',model,fs,ts,full,train,rs,fs.edge_features.detach().numpy())
    exp.initialize()
    # A small original chronological query with an eligible historical event.
    for u,v,t in zip(full.src_node_ids[:100],full.dst_node_ids[:100],full.node_interact_times[:100]):
        try: values,others,other_vals,base=exp.explain_instance(int(u),int(v),float(t),silent=True,max_num_samples=12)
        except AssertionError as err:
            if 'contains no events' in str(err):continue
            raise
        assert len(values)>0 and all(np.isfinite(float(x[-1])) for x in values)
        return dict(host=verify_host(),checkpoint=sha256(ck),src=int(u),dst=int(v),time=float(t),base=float(base),records=[list(x) for x in values],remaining_events=list(others),remaining_credits=list(other_vals),sample_cap=12)
    raise RuntimeError('No eligible query')
mode=sys.argv[1];result=(mem if mode=='mem' else shapley)();result['seconds']=time.perf_counter()-start
(dest/'tables'/f'original_{mode}.json').write_text(json.dumps(result,indent=2,default=lambda v:v.item() if isinstance(v,np.generic) else str(v)))

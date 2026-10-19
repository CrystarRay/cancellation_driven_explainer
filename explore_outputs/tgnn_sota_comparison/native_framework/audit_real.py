"""Fresh native replay of a completed Ours run; no explanation re-selection."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from host import load_host, sha256

parser = argparse.ArgumentParser()
parser.add_argument('--run', type=Path, required=True)
parser.add_argument('--data-folder', type=Path, required=True)
args = parser.parse_args()
run, folder = args.run.resolve(), args.data_folder.resolve()
manifest = json.loads((run/'manifest.json').read_text())
assert manifest['status']=='complete'
assert sha256(run/'ledger.jsonl')==manifest['ledger_sha256']
checkpoint = Path(manifest['model_config']['trained_model_path'])
assert sha256(checkpoint)==manifest['checkpoint_sha256']
native,config=load_host(manifest['dataset_config'],'cpu',checkpoint,folder)
torch.set_num_threads(1)
model,full,train,_,_,sampler,_,_=native.load_model_and_data()
rows=[json.loads(x) for x in (run/'ledger.jsonl').read_text().splitlines()]
checks=[]
for row in rows:
    name=f"{row['src']}_to_{row['dst']}_{row['timestamp']}.npz"
    path=run/'explanations'/name
    assert sha256(path)==row['explanation_sha256']
    saved=np.load(path,allow_pickle=True)['explanations']
    _,_,sg_src,sg_dst=native.get_prediction(model,sampler,np.array([row['src']]),
                                           np.array([row['dst']]),np.array([row['timestamp']]))
    events=np.unique(np.concatenate([sg_src.get_events().ravel(),sg_dst.get_events().ravel()]))
    events=events[events!=0]
    assert saved.shape==(len(events),len(events))
    for k,coalition in enumerate(saved):
        ids=coalition[coalition!=0]
        assert len(ids)==k+1 and len(np.unique(ids))==len(ids) and np.isin(ids,events).all()
    assert all((times < row['timestamp']).all() for g in (sg_src,sg_dst) for times in g.timestamps)
    audit=json.loads((run/name.replace('.npz','.audit.json')).read_text())
    assert audit['candidate_count']==len(events)
    assert audit['native_model_instances_for_selection']==len(events)+1
    assert max(audit['baseline_identity_error'],audit['singleton_identity_max_error'])<=1e-5
    replay=native.evaluate_file(name,str(run/'explanations'),model,sampler,full)
    previous=pd.read_csv(run/name.replace('.npz','.csv'))
    errors=[]
    for col in ['logit_complete','logits_pos','logits_neg','fidelity_plus_logit']:
        error=float(np.max(np.abs(replay[col].values-previous[col].values)))
        errors.append(error)
        assert error<1e-5,(name,col,error)
    value=float(replay.iloc[manifest['threshold_index']].fidelity_plus_logit)
    assert abs(value-row['fidelity'])<1e-5
    checks.append({'target':{k:row[k] for k in ['src','dst','timestamp']},
                   'candidate_count':len(events),'replay_max_error':max(errors),
                   'selected_count_primary':int(np.floor(len(events)*manifest['threshold'])),
                   'singleton_identity_max_error':audit['singleton_identity_max_error']})
report={'status':'PASS','targets':len(checks),'native_budget_evaluations':len(checks)*52,
        'max_replay_error':max(r['replay_max_error'] for r in checks),
        'checkpoint_sha256':sha256(checkpoint),'checks':checks}
with (run/'posthoc_native_audit.json').open('x') as stream:
    json.dump(report,stream,indent=2)
print(json.dumps(report,indent=2))

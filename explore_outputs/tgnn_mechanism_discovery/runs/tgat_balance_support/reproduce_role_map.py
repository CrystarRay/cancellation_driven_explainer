"""Recompute descriptive role pairs on old, already examined development contexts."""
from pathlib import Path
import hashlib
import json
import numpy as np
ROOT=Path(__file__).resolve().parents[4];BASE=ROOT/'explore_outputs/tgnn_mechanism_discovery'
old=json.loads((Path(__file__).with_name('role_map_development.json')).read_text())
for p,digest in old['inputs_sha256'].items():assert hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==digest
result={}
for ds in ('wikipedia','reddit'):
    p=BASE/f'results/{ds}_cancellation_geometry_development_outcomes.json';source=json.loads(p.read_text())
    w=np.load(ROOT/source['vectors_file'])['weights'];groups={k:[] for k in old['datasets'][ds]}
    for case in source['cases']:
        values={k:[] for k in groups}
        for row in case['contexts']['old'].values():
            paths=row['paths']
            for i,a in enumerate(paths):
                for b in paths[i+1:]:
                    u,v=w[a['vector_index']],w[b['vector_index']];den=np.linalg.norm(u)*np.linalg.norm(v)
                    if den<=1e-12:continue
                    side='same_endpoint' if a['group']//2==b['group']//2 else 'different_endpoint'
                    role='same_role' if a['group']%2==b['group']%2 else 'different_role'
                    values[side+'_'+role].append(float(u@v/den))
        for k,v in values.items():
            if v:groups[k].append((float(np.mean(np.array(v)<0)),float(np.mean(v))))
    result[ds]={k:{'queries':len(v),'query_mean_negative_cosine_rate':float(np.mean(np.array(v)[:,0])),
                   'query_mean_cosine':float(np.mean(np.array(v)[:,1]))} for k,v in groups.items()}
    for k,row in result[ds].items():
        for name,v in row.items():np.testing.assert_allclose(v,old['datasets'][ds][k][name],atol=1e-12,rtol=0)
print('Development role map exact reproduction PASS')

"""Check selected donors and compact readout dependencies independently against the original event CSV."""
import argparse
import importlib.util
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
EXP=ROOT.parent
FEX3=EXP/'autonomous_tgn_feature_explainer_fex3'
spec=importlib.util.spec_from_file_location('fex3_validator',FEX3/'source/audit.py')
audit3=importlib.util.module_from_spec(spec);spec.loader.exec_module(audit3)
audit3.OUT=ROOT/'audit'

def inspect(check_arrays=False):
    c=pd.read_csv(ROOT/'cohort.csv')
    seal=audit3.read(ROOT/'cohort_lock.json');assert audit3.sha(ROOT/'cohort.csv')==seal['sha256']
    for p,hashval in seal['registries'].items():assert audit3.sha(Path(p))==hashval
    z=audit3.inspect_cohort(c,'source_message','destination_message')
    tst=c[c.split=='test'];fex3=pd.read_csv(FEX3/'cohort.csv')
    assert not set(zip(tst.source,tst.destination))&set(zip(fex3.source,fex3.destination))
    assert not set(tst[['query','source_message','destination_message']].to_numpy().flatten())&set(fex3[['query','source_message','destination_message']].to_numpy().flatten())
    z=z[z.split=='test']
    summary=dict(n_confirmation_targets=len(tst),n_confirmation_donors=z.event.nunique(),n_donors_with_feature_vector_seen_in_fit=z.exact_feature_value_in_fit.sum(),previously_sampled_batch_count=tst.previously_sampled_batch.sum(),registry_count=len(seal['registries']),no_direct_slot_donors=(z.direct_slots==0).sum())
    audit3.write(ROOT/'audit/cohort.json',summary)
    if not check_arrays:return summary
    *_,history,x=audit3.timeline_inputs()
    checks=[]
    for seed in (11,29,47):
        folder=ROOT/'contexts'/f'seed{seed}';sm=audit3.read(folder/'qualification.json')
        assert audit3.sha(ROOT/'final_lock.json')==sm['final_lock_sha256']
        assert audit3.sha(folder/'checks.csv')==sm['registry_checks_sha256']
        assert audit3.sha(ROOT/'cohort.csv')==sm['cohort_sha256']
        val=pd.read_csv(folder/'checks.csv')
        assert np.isfinite(val[['native','original_error','reference_error','partial_error','fd_error','path_add_error']]).all().all()
        assert len(val)==12 and set(val['query'])==set(tst['query'])
        for record in tst.to_dict('records'):
            query=record['query'];rows=z[z['query']==query]
            with np.load(folder/f'q{query}.npz') as a:
                assert np.array_equal(rows.event.values,a['events'])
                nodes=np.array([record['source'],record['destination']]);times=np.full(2,record['time'])
                for layer in (2,1):
                    edge,nbr,ts=audit3.slots(history,nodes,times)
                    assert np.array_equal(nbr.ravel(),a[f'nodes{layer-1}'])
                    assert np.array_equal(edge,a[f'edges{layer}'])
                    assert np.array_equal(ts.ravel(),a[f'times{layer-1}'])
                    nodes=nbr.ravel();times=ts.ravel()
                for j,rr in enumerate(rows.itertuples(index=False)):
                    assert np.array_equal(a['recipient'][a['recipient_event_index']==j],json.loads(rr.recipients))
            assert json.loads(val.set_index('query').loc[query,'direct_slots'])==rows.direct_slots.to_list()
        checks.append(dict(seed=seed,**val[['original_error','reference_error','partial_error','fd_error','path_add_error']].max().to_dict(),contexts=len(val),retrieval_slots=220*len(val)))
    pd.DataFrame(checks).to_csv(ROOT/'audit/numerical.csv',index=False)
    return checks
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--qualification',action='store_true');a=parser.parse_args()
    print(inspect(a.qualification))

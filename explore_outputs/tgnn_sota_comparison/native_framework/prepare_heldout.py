"""Prospective ten-target pilot using the actual trainer's temporal test pool."""
import json
from pathlib import Path
import random

import numpy as np
from host import ROOT, load_host, sha256

folder = Path('/home/chenruizhang/projects/LLM_Counterfactual_for_gnn/cleaner_pipline_for_tgat/data/wikipedia')
native, config = load_host('Wikipedia', 'cpu', ROOT/'runs/native_wiki_epoch1/TGAT_seed0.pkl', folder)
from DyGLib.utils.DataLoader import get_link_prediction_data
_, _, full, train, _, test = get_link_prediction_data(
    val_ratio=config.train.val_ratio, test_ratio=config.train.test_ratio, node_dim=config.model.node_dim)
random.seed(42)
selection = native.select_test_edges(test, train, 10)
targets = [{'src':int(s),'dst':int(d),'timestamp':float(t)} for s,d,t,_ in zip(*selection)]
audit=[]
for target in targets:
    mask = ((full.src_node_ids==target['src']) & (full.dst_node_ids==target['dst']) &
            (full.node_interact_times==target['timestamp']))
    ids=full.edge_ids[mask]
    assert len(ids)==1 and not np.isin(ids,train.edge_ids).any() and np.isin(ids,test.edge_ids).all()
    audit.append(dict(target,event_id=int(ids[0]),in_actual_training=False,in_actual_temporal_test=True))
path=ROOT/'runs/native_wiki_heldout_targets.json'
with path.open('x') as stream:
    json.dump({'dataset_config':'Wikipedia', 'data_sha256':[
        sha256(Path(config.data.folder+getattr(config.data,f)))
        for f in ('index_file','edge_feat_file','node_feat_file')],
        'selection':'native select_test_edges restricted to actual trainer temporal test; random.seed(42)',
        'targets':targets},stream,indent=2)
report={'targets_sha256':sha256(path),'actual_training_overlap':0,'actual_temporal_test_count':10,'targets':audit}
(ROOT/'runs/native_wiki_heldout_target_audit.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))

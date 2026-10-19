"""Freeze the first native ten-target pilot and audit actual training overlap."""
import json
from pathlib import Path
import random

import numpy as np

from host import ROOT, load_host, sha256

data_folder = Path('/home/chenruizhang/projects/LLM_Counterfactual_for_gnn/cleaner_pipline_for_tgat/data/wikipedia')
checkpoint = ROOT / 'runs/native_wiki_epoch1/TGAT_seed0.pkl'
native, config = load_host('Wikipedia', 'cpu', checkpoint, data_folder)
from DyGLib.utils.DataLoader import get_link_prediction_data
_, _, full, train, _, _ = get_link_prediction_data(val_ratio=.1, test_ratio=.1, node_dim=config.model.node_dim)
random.seed(42)
selection = native.select_test_edges(full, train, 10)
targets = [{'src':int(s), 'dst':int(d), 'timestamp':float(t)} for s,d,t,_ in zip(*selection)]
data_hashes = [sha256(Path(config.data.folder + getattr(config.data, field)))
               for field in ('index_file', 'edge_feat_file', 'node_feat_file')]
target_file = ROOT / 'runs/native_wiki_pilot_targets.json'
with target_file.open('x') as stream:
    json.dump({'dataset_config':'Wikipedia', 'data_sha256':data_hashes,
               'selection':'native select_test_edges, random.seed(42)', 'targets':targets}, stream, indent=2)
_, _, actual_full, actual_train, _, actual_test = get_link_prediction_data(
    val_ratio=config.train.val_ratio, test_ratio=config.train.test_ratio, node_dim=config.model.node_dim)
audit=[]
for target in targets:
    mask = ((actual_full.src_node_ids == target['src']) & (actual_full.dst_node_ids == target['dst']) &
            (actual_full.node_interact_times == target['timestamp']))
    ids = actual_full.edge_ids[mask]
    audit.append(dict(target, event_ids=ids.tolist(),
                      in_actual_training=bool(np.isin(ids,actual_train.edge_ids).any()),
                      in_actual_temporal_test=bool(np.isin(ids,actual_test.edge_ids).all())))
report={'targets_sha256':sha256(target_file),'targets':audit,
        'actual_training_overlap':sum(t['in_actual_training'] for t in audit),
        'actual_temporal_test_count':sum(t['in_actual_temporal_test'] for t in audit)}
(ROOT/'runs/native_wiki_pilot_target_audit.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))

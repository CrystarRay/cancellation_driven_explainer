"""Final integrity and chronology audit; artifact manifest."""
import hashlib
import json
from pathlib import Path
import subprocess
import numpy as np
import pandas as pd
import torch

HERE=Path(__file__).resolve().parent
PARENT=HERE.parent/'agop_memory_event_bridge_v1'
def read(p): return json.loads(p.read_text())
def sha(p):
    digest=hashlib.sha256()
    with p.open('rb') as file:
        for block in iter(lambda:file.read(1048576),b''): digest.update(block)
    return digest.hexdigest()

def main():
    for relative,expected in read(HERE/'SELECTION_LOCK.json').items():
        assert sha(HERE/relative)==expected
    for relative,expected in read(HERE/'SOURCE_LOCK.json').items():
        assert sha(HERE/relative)==expected,relative
    parent=read(HERE/'PARENT_LOCK.json')
    for relative,expected in parent.items(): assert sha(PARENT/relative)==expected,relative
    sources=read(HERE/'EXTERNAL_SOURCES.json')
    for name,record in sources.items():
        for relative,expected in record['files'].items():
            assert sha(Path(record['path'])/relative)==expected,(name,relative)
    allrows=pd.read_csv(HERE/'full_table.csv'); newrows=pd.read_csv(HERE/'external_table.csv')
    assert len(allrows)==1020 and len(newrows)==240
    assert allrows.groupby(['method','retained']).size().eq(20).all()
    assert np.isfinite(allrows[['probability_difference','kl','absolute_logit_change']]).all().all()
    data=torch.load(HERE/'fixture.pt',weights_only=False,map_location='cpu')
    train=read(HERE/'tempme/TRAINING_INPUTS.json')
    assert float(data['initial']['last_update'].max())<train['timestamp']<data['timestamp']
    anchors={c['anchor'] for c in data['cases']}
    training={tuple(x) for x in train['training_pairs']}
    validation={tuple(x) for x in train['validation_pairs']}
    assert not training&validation
    assert all(not (set(pair)&anchors) for pair in training|validation)
    best=read(HERE/'tempme/TRAINING_LOG.json')
    assert best['best_epoch']==min(best['epochs'],key=lambda x:x['validation_loss'])['epoch']
    checkpoint=data['config']['paths']['checkpoint']
    assert sha(Path(checkpoint))==read(HERE/'FIXTURE.json')['checkpoint_sha256']
    assert read(HERE/'EVALUATION_AUDIT.json')['passed']
    git=subprocess.run(['git','diff','--exit-code'],capture_output=True,text=True)
    assert git.returncode==0
    audit={'passed':True,'parent_files_unchanged':len(parent),'external_selections':len(newrows),
           'total_table_rows':len(allrows),'methods':len(allrows.method.unique()),
           'queries_per_method_budget':20,'unchanged_tracked_files':True,
           'checkpoint_unchanged':True,'training_validation_disjoint':True,
           'training_precedes_evaluation':True,'evaluation_anchors_excluded_from_explainer_training':True,
           'model_qualification':read(HERE/'mem/AUDIT.json'),
           'tempme_qualification':read(HERE/'tempme/ADAPTER_CHECK.json')}
    (HERE/'FINAL_AUDIT.json').write_text(json.dumps(audit,indent=2)+'\n')
    manifest={}
    for path in sorted(HERE.rglob('*')):
        if path.is_file() and path.name!='MANIFEST.json':
            manifest[str(path.relative_to(HERE))]={'bytes':path.stat().st_size,'sha256':sha(path)}
    (HERE/'MANIFEST.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps({'passed':True,'artifacts':len(manifest),'parent_files_unchanged':len(parent),
                      'rows':len(allrows)}))

if __name__=='__main__': main()

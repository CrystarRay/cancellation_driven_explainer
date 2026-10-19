"""Frozen pilot method on the disjoint remaining60 public target IDs."""
from __future__ import annotations
import argparse
from dataclasses import asdict
from datetime import datetime,timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import tarfile

import pandas as pd

ROOT=Path(__file__).resolve().parents[4]
BASE=ROOT/'explore_outputs/tgnn_mechanism_discovery'
RUN=Path(__file__).resolve().parent
PILOT=RUN.parent/'tgat_signed_pair_explainer'
PROTOCOL=BASE/'PREREG_TGAT_SIGNED_PAIR_ELIGIBLE_VALIDATION.md'
spec=importlib.util.spec_from_file_location('locked_pilot',PILOT/'experiment.py')
e=importlib.util.module_from_spec(spec);spec.loader.exec_module(e)
e.RUN=RUN;e.LOCK=RUN/'lock.json';e.PROTOCOL=PROTOCOL


def remainder(ds):
    old=json.loads((PILOT/f'{ds}_plan.json').read_text())
    first=[c['target']['event_id'] for c in old['cases']]
    assert len(first)==len(set(first))==40 and not old['rejected_before_quota']
    _,data,frozen=e._load(ds);table=pd.read_csv(e.target_file(ds),header=None)
    rows=[]
    for u,i,ts,event_id in table.itertuples(index=False,name=None):
        target=e.target_from_id(data.events,int(event_id))
        if (target.source,target.destination)!=(int(u),int(i)) or abs(target.timestamp-float(ts))>1e-3:
            raise RuntimeError('Published target is not current processed target')
        priority=hashlib.sha256(f'signed-pair-20261017:{ds}:{int(event_id)}'.encode()).hexdigest()
        rows.append((priority,target))
    rows.sort(key=lambda x:x[0])
    if [t.event_id for _,t in rows[:40]]!=first:raise RuntimeError('Pilot first40 is not the SHA256 prefix')
    selected=[];ineligible=[]
    for priority,target in rows[40:]:
        chosen=e.six_candidates(frozen.neighbor_finder,target,frozen.num_neighbors)
        if chosen is None:
            ineligible.append(target.event_id)
            continue
        ids,windows=chosen
        selected.append({'target':asdict(target),'priority':priority,'candidates':ids,'windows':windows})
    assert len(selected)>=57 and len(selected)+len(ineligible)==60
    assert not set(first)&{c['target']['event_id'] for c in selected}
    return {'dataset':ds,'source_target_count':len(table),'pilot_excluded_target_ids':first,
            'remaining_denominator':60,'ineligible_target_ids':ineligible,'cases':selected}


def hashes():
    pilot_lock=json.loads((PILOT/'lock.json').read_text())
    files=[PROTOCOL,*[RUN/n for n in ('validation.py','analyze.py','audit.py','command.sh','idea_card.md','variant_spec.json')],
           PILOT/'lock.json',PILOT/'run_summary.json',
           RUN.parent/'tgat_signed_pair_validation/FEASIBILITY_FAILURE.md',
           RUN.parent/'tgat_signed_pair_validation/prepare_output.txt',
           BASE/'PREREG_TGAT_SIGNED_PAIR_VALIDATION.md',
           RUN.parent/'tgat_signed_pair_validation/validation.py',
           *[PILOT/f'{ds}_plan.json' for ds in e.DATASETS],
           *[Path(p) for p in pilot_lock['provenance']]]
    return {str(p):e.sha256_file(p) for p in dict.fromkeys(files)}


def prepare():
    for ds in e.DATASETS:e.save(RUN/f'{ds}_plan.json',remainder(ds))
    locked={'created_at':datetime.now(timezone.utc).isoformat(),
            'git_head':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
            'pilot_lock_sha256':e.sha256_file(PILOT/'lock.json'),
            'provenance':hashes(),
            'plans':{ds:e.sha256_file(RUN/f'{ds}_plan.json') for ds in e.DATASETS}}
    e.save(e.LOCK,locked)
    with tarfile.open(RUN/'locked_sources.tar.gz','w:gz') as archive:
        for name in locked['provenance']:
            p=Path(name)
            if p.suffix in ('.py','.sh','.md','.yaml'):
                archive.add(p,arcname=str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else f'external/{p.name}')
    print(json.dumps({ds:{'eligible':len(json.loads((RUN/f'{ds}_plan.json').read_text())['cases']),
                           'ineligible':json.loads((RUN/f'{ds}_plan.json').read_text())['ineligible_target_ids']}
                      for ds in e.DATASETS}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=('prepare','explain','seal','evaluate'))
    p.add_argument('--dataset',choices=e.DATASETS);a=p.parse_args()
    if a.stage=='prepare':prepare()
    elif a.stage=='explain':e.explain(a.dataset)
    elif a.stage=='seal':e.seal_selections()
    else:e.evaluate(a.dataset)

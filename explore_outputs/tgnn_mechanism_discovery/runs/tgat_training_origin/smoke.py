"""Fixed first-two-query identity smoke on the completed first normal trajectory."""
from pathlib import Path
import importlib.util
import json
import torch
run=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('locked_origin',run/'experiment.py');e=importlib.util.module_from_spec(spec);spec.loader.exec_module(e)
from sampling_cliff.history_prediction import _load
plan=e.read_plan('wikipedia');_,_,frozen=_load('wikipedia')
p=run/'wikipedia_101_normal/step1024.pth';frozen.model.load_state_dict(torch.load(p,map_location='cpu',weights_only=False)['model'])
spec=importlib.util.spec_from_file_location('locked_coherence',e.BASE/'runs/tgat_history_coherence/experiment.py');c=importlib.util.module_from_spec(spec);spec.loader.exec_module(c)
rows=[e.diagnostic_case(frozen,case,c) for case in plan['cases'][:2]]
p=e.RESULTS/'wikipedia_training_origin_smoke2.json';assert not p.exists();e._save(p,{'lock_sha256':e.sha256_file(e.LOCK),'cases':rows})
print('First two fixed-query native and rotation identity smoke PASS')

"""Early engineering audit on completed Wikipedia output; no gate amendments."""
import importlib.util
import json
from pathlib import Path
run=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('frozen_training_audit',run/'audit.py');a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)
source=a.load(a.RESULTS/'wikipedia_training_origin_diagnostics.json');plan=a.load(a.RESULTS/'wikipedia_training_origin_plan.json')
count=0
for key,trajectory in source['trajectories'].items():
    for step,row in trajectory.items():a.check_tree(a.analyze_cases(row['cases'],plan),row['summary']);count+=len(row['cases'])
for seed in (101,202,303):assert source['trajectories'][f'{seed}/normal']['0']==source['trajectories'][f'{seed}/shuffled']['0']
record={'status':'PASS','role_and_label_cases':count,'paired_initial_output_identity':True,'gate_changes':False}
(run/'wikipedia_preaudit.json').write_text(json.dumps(record,indent=2)+'\n');print(record)

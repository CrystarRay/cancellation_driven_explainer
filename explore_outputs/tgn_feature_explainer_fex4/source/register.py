"""Seal the primary comparison after development and before extracting test snapshots."""
import json, hashlib
from pathlib import Path

root = Path(__file__).resolve().parents[1]
target = root/'final_lock.json'
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
sources = [root/p for p in ('cohort.csv','cohort_lock.json','BENCHMARK_PROTOCOL.md','BASELINE_COMPATIBILITY.md','source/agop.py','source/published.py','source/harness.py','source/contexts.py','agop/decision.json','agop/REVISION_PROTOCOL.md')]
for name in ('run.py','revisions.py','model_data.py','subgame.py'):
    sources.append(root.parent/'autonomous_tgn_feature_explainer_fex3/source'/name)
for seed in [11,29,47]:
    sources.append(root.parent/f'tgn_feature_discovery_fex2/raw/seed{seed}/geometry.npz')
primary=json.loads((root/'agop/decision.json').read_text())['primary']
assert len(list(root.glob('runs/dev/seed*/*/evaluated.json')))==24
manifest={'primary':primary,'other_agop_method':'agop_secant','development_target_seeds':24,'seeds':[11,29,47],'k':[4,8,16,32],'secondary_subgame':'first four query IDs in batch order, eight prespecified active cells; exact two-partition Owen and flat Shapley','selection':'abs descending then event-major raw index ascending','outcomes':['absolute selected removal logit change','absolute keep-only logit error'],'methods':['gradient','gradinput','distance','midpoint','ig16','ablation','owen4','agop','cov','pca','v1','agop_secant','temporal_owen','kernelshap'],'baselines_locked':{str(p.relative_to(root.parent)):digest(p) for p in sources}}
if target.exists():
    assert json.loads(target.read_text())==manifest
else:
    assert not list(root.glob('contexts/**/q*.npz'))
    target.write_text(json.dumps(manifest,indent=2)+'\n')

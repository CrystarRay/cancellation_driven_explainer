"""Stages with explicit shared selection and confirmation barriers."""
import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from benchmark import *
def run_job(job):
    stage,split,seed,item=job
    if stage=='qualify':qualify(item)
    elif stage=='select':select(split,seed,item)
    else:evaluate(split,seed,item)
    return item[:2]
def launch(stage,split,kind='all'):
    jobs=[(stage,split,s,item) for s in ([11] if split=='dev' else SEEDS) for item in spec(split) if kind=='all' or (item[1]=='two')==(kind=='two')]
    if not jobs:return
    workers=min(len(jobs),int(os.environ.get('H0_WORKERS','12')))
    with ProcessPoolExecutor(workers,mp_context=get_context('fork')) as pool:
        for item in pool.map(run_job,jobs,chunksize=1):print(stage,split,item,flush=True)
def release():
    path=ROOT/'locks/release.json'
    assert not path.exists() and not list((ROOT/'runs/test').rglob('scores.npz'))
    dev=spec('dev')
    assert all((folder('dev',11,q,c)/'assessment.json').exists() for q,c,e in dev)
    paths=[ROOT/n for n in ['PROTOCOL.md','cohort.csv','locks/cohort.json','locks/ig.json','locks/dev_selections.json','audit/registration.md','source/benchmark.py','source/execute.py','source/native_h0.py']]
    paths+=list((ROOT/'audit').glob('*dev*.csv'))
    paths+=[ROOT.parent/'tgn_feature_discovery_fex2'/f'raw/seed{s}/geometry.npz' for s in SEEDS]
    paths+=[ROOT.parent/'historical_feature_explainer_fex1'/f'seed{s}/geometry.npz' for s in SEEDS]
    dump(path,dict(seeds=SEEDS,methods=METHODS,budgets=KS,games=spec('test'),hashes={os.path.relpath(p,ROOT):sha(p) for p in paths}))
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['qualify','lockig','select','barrier','measure','release'])
    parser.add_argument('split',nargs='?',default='dev');parser.add_argument('--kind',default='all')
    a=parser.parse_args();torch.set_num_threads(1)
    if a.stage=='lockig':lockig()
    elif a.stage=='barrier':barrier(a.split,[11] if a.split=='dev' else SEEDS)
    elif a.stage=='release':release()
    else:launch(a.stage,a.split,a.kind)
if __name__=='__main__':main()

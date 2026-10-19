"""Frozen native four-baseline / response-search evaluation matrix."""
import argparse
import sys
import contextlib
import io
import json
from pathlib import Path
import random
import time
import traceback
import numpy as np
import torch
sys.path.insert(0, str(Path(__file__).resolve().parent.parent/'cross_model_v1'))
from engine import SOURCE, load, inputs, sha256, write_json
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import native_module
from selection import select
from cody_bridge import QIEAWrapper, BoundedCoDy

ROOT = HERE.parent/'runs/qiea_cross_model_v2'


def verify():
    for filename in ('source_lock.json','plans_lock.json'):
        for p, digest in json.loads((ROOT/filename).read_text()).items():
            assert sha256(p)==digest, p


def run(args):
    verify()
    plan_path=ROOT/args.cell/f'{args.cohort}_plan.json'
    plan=json.loads(plan_path.read_text())
    out=ROOT/args.cell/args.cohort/args.method
    out.mkdir(parents=True,exist_ok=False)
    write_json(out/'code_lock.json',{str(p.resolve()):sha256(p) for p in HERE.glob('*.py')})
    torch.set_num_threads(1)
    torch.manual_seed(0)
    np.random.seed(0)
    random.seed(0)
    cfg,events,model,explainer,checkpoint=load(plan['dataset'],plan['backbone'])
    assert sha256(checkpoint)==plan['checkpoint_sha256']
    memory = model.memory.memory.clone() if args.cell.startswith('tgn_') else None
    last_update = model.memory.last_update.clone() if memory is not None else None
    table=np.loadtxt(plan['target_file'],delimiter=',')
    module_files={'qiea':'QIEA-TGX_run.py','greedy':'GreeDy_run.py','random':'random_run.py'}
    module=native_module(module_files[args.method]) if args.method in module_files else None
    manifest={'status':'RUNNING','method':args.method,'plan_sha256':sha256(plan_path),'results':[]}
    write_json(out/'manifest.json',manifest)
    try:
        with torch.no_grad():
            for case in plan['cases']:
                j,index=case['row_index'],case['source_row_index']
                assert np.array_equal(case['target'],table[index])
                candidates=set(case['candidates'])
                calls=[]
                native=model.get_prob
                def observe(*a,**kw):
                    value=native(*a,**kw)
                    kept=kw.get('edge_idx_preserve_list')
                    if isinstance(kept,(list,np.ndarray)) and not kw.get('logit',False):
                        keep=set(map(int,kept))
                        if keep.issubset(candidates):
                            calls.append({'deleted':sorted(candidates-keep),'probability':float(value[0])})
                    return value
                started=time.monotonic()
                captured=io.StringIO()
                model.get_prob=observe
                try:
                    with contextlib.redirect_stdout(captured):
                        if args.method in ('ours','corrected'):
                            if args.method == 'ours':
                                chosen,landscape=select(model,case,50000)
                            else:
                                from refinement import corrected
                                chosen,landscape=corrected(model,case)
                            write_json(out/f'selection_{j:02d}.json',chosen)
                            write_json(out/f'landscape_{j:02d}.json',landscape)
                            deleted=chosen['methods']['mechanism_combination']['deleted']
                            expected=None
                            raw={'selection_seconds':chosen['selection_seconds'],
                                 'native_full_calls':chosen['native_full_calls'],
                                 'surrogate_top_layer_instances':chosen['surrogate_top_layer_instances']}
                        elif args.method=='cody':
                            assert memory is None or model.forbidden_memory_update
                            wrapper=QIEAWrapper(model,events,case)
                            result=BoundedCoDy(wrapper).explain(int(case['target'][3]))
                            deleted=sorted(map(int,result.event_ids))
                            expected=float(torch.sigmoid(torch.tensor(result.counterfactual_prediction)))
                            raw={'official_search':'CoDy temporal 200','evaluations':wrapper.evaluations,
                                 'adapter':'QIEA candidate/cap; TGN frozen memory, no trajectory replay'}
                        else:
                            if args.method=='qiea':
                                result,n,p0,loops,_=module.EA(explainer,model,0,0,table,events.copy(),index,1,cfg,0,0,[1,500],cfg.func_index)
                                size,fidelity=int(result[2]),float(result[1])
                            elif args.method=='greedy':
                                result,n,p0,_,loops,_=module.greedy_run(events,model,table,index,time.time(),0,1,cfg.sparse_ratio,cfg,explainer)
                                size,fidelity=int(result[-1][2]),float(result[-1][1])
                            else:
                                result=module.random_run_sp(events,model,table,index,0,1,cfg.sparse_ratio,cfg,explainer,cfg.n_trials)
                                _,fidelity,size,n,_,p0,loops=result
                                size=int(size)
                            assert n==len(candidates) and set(explainer.candidate_events)==candidates
                            assert abs(float(p0)-case['p_full'])<1e-6
                            expected=float(p0)-float(fidelity)
                            matches=[v for v in calls if len(v['deleted'])==size and abs(v['probability']-expected)<1e-6]
                            assert matches, (args.method,j,'native output missing in evaluations')
                            deleted=matches[0]['deleted']
                            raw={'native_result':result,'native_loops':loops,'evaluations':calls}
                finally:
                    model.get_prob=native
                    (out/f'native_{j:02d}.log').write_text(captured.getvalue())
                cap=case['native_greedy_budget'] if args.method=='greedy' else case['qiea_budget']
                assert len(set(deleted))==len(deleted)<=cap and set(deleted).issubset(candidates)
                write_json(out/f'decision_{j:02d}.json',{'deleted':deleted,'raw':raw})
                full=float(native(*inputs(case['target']))[0])
                replay=float(native(*inputs(case['target']),edge_idx_preserve_list=sorted(candidates-set(deleted)))[0])
                assert abs(full-case['p_full'])<1e-6
                if expected is not None:
                    assert abs(replay-expected)<1e-6,(expected,replay)
                if memory is not None:
                    assert torch.equal(memory,model.memory.memory) and torch.equal(last_update,model.memory.last_update)
                row={'row_index':j,'source_row_index':index,'event_id':int(case['target'][3]),
                     'deleted':deleted,'p_full':full,'p_deleted':replay,'fidelity_pp':100*(full-replay),
                     'native_cap':cap,'matches_common_cap':cap==case['qiea_budget'],
                     'seconds':time.monotonic()-started,'calls_recorded':len(calls)}
                write_json(out/f'result_{j:02d}.json',row)
                manifest['results'].append(row)
                write_json(out/'manifest.json',manifest)
                print(json.dumps({'cell':args.cell,'cohort':args.cohort,'method':args.method,'completed':j+1,'seconds':row['seconds']}),flush=True)
        manifest['status']='COMPLETE'
        manifest['mean_fidelity_pp']=float(np.mean([r['fidelity_pp'] for r in manifest['results']]))
    except BaseException:
        manifest['status']='FAILED'
        (out/'failure.txt').write_text(traceback.format_exc())
        raise
    finally:
        write_json(out/'manifest.json',manifest)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--cell',required=True)
    p.add_argument('--cohort',choices=['development','confirmation'],required=True)
    p.add_argument('--method',choices=['ours','corrected','qiea','greedy','random','cody'],required=True)
    run(p.parse_args())

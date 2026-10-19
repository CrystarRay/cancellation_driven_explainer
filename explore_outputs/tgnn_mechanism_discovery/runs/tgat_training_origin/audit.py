"""Independent split/schedule/trajectory/role/label/gate and native replay audit."""
from datetime import datetime
import hashlib
import json
from pathlib import Path
import random
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[4];BASE=ROOT/'explore_outputs/tgnn_mechanism_discovery';RESULTS=BASE/'results';RUN=Path(__file__).resolve().parent
STEPS=(0,1,8,64,256,1024);SEEDS=(101,202,303)
def load(p):return json.loads(p.read_text())
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for block in iter(lambda:f.read(1048576),b''):h.update(block)
    return h.hexdigest()
def close(a,b,tol=1e-12):np.testing.assert_allclose(a,b,atol=tol,rtol=0)
def check_tree(a,b):
    assert set(a)==set(b)
    for k,v in a.items():
        if isinstance(v,dict):check_tree(v,b[k])
        elif v is None:assert b[k] is None
        else:close(v,b[k])
def tensor_digest(state):
    h=hashlib.sha256()
    for name,value in sorted(state.items()):h.update(name.encode());h.update(value.detach().cpu().numpy().tobytes())
    return h.hexdigest()
def qualified(raw):
    d0,dp,dc,da=[raw[k] for k in ('d0','dp','dc','da')];ep,ec,ea=dp-d0,dc-d0,da-d0
    recursive=max(abs(ep),abs(ec))-abs(ea);total=max(abs(dp),abs(dc))-abs(da)
    for name,value in [('ep',ep),('ec',ec),('ea',ea),('recursive_gain',recursive),('total_gain',total),('interaction',ea-ep-ec)]:close(value,raw[name])
    answer=bool(raw['eligible'] and ep*ec<0 and min(abs(ep),abs(ec))>=.01 and recursive>=.01 and total>=.01)
    assert answer==raw['qualified'];return answer

def roles(affine):
    w=np.asarray(affine['weights']);paths=affine['paths'];groups={k:[] for k in ('cross_same_role','within_same_role','cross_different_role','within_different_role')}
    for i in range(len(w)):
        for j in range(i):
            den=np.sqrt(np.sum(w[i]**2)*np.sum(w[j]**2))
            if den<=1e-12:continue
            name=('cross' if paths[i]['group']//2!=paths[j]['group']//2 else 'within')+('_same_role' if paths[i]['group']%2==paths[j]['group']%2 else '_different_role')
            groups[name].append(float(np.sum(w[i]*w[j])/den))
    return {name:{'pairs':len(v),'negative_fraction':float(sum(x<0 for x in v)/len(v)) if v else None,'mean_cosine':float(sum(v)/len(v)) if v else None} for name,v in groups.items()}

def analyze_cases(cases,plan):
    assert len(cases)==len(plan['cases'])==32
    groups={k:[] for k in ('cross_same_role','within_same_role','cross_different_role','within_different_role')};qs=[];rotation=[];norms=[]
    for case,locked in zip(cases,plan['cases']):
        assert case['target_event_id']==locked['probe']['target']['event_id'] and case['event']==locked['event']
        m=case['measurement'];a=m['affine'];w=np.array(a['weights']);d=np.array(a['deltas'])
        assert [(p['name'],p['group'],p['row']) for p in a['paths']]==[(p['name'],p['group'],p['row']) for p in locked['paths']]
        terms=(w*d).sum(1);close(terms,a['packet_effects']);ep=[float(sum(v for p,v in zip(a['paths'],terms) if p['group']//2==s)) for s in (0,1)]
        close(ep,a['endpoint_effects']);budget=sum(map(abs,ep));close(a['normalized_cancellation'],(budget-abs(sum(ep)))/budget if budget else 0)
        own=roles(a)
        for name,row in own.items():
            assert row['pairs']==case['roles'][name]['pairs']
            for key in ('negative_fraction','mean_cosine'):
                if row[key] is None:assert case['roles'][name][key] is None
                else:close(row[key],case['roles'][name][key])
            if row['pairs']:groups[name].append(row)
        norms.extend(np.linalg.norm(w,axis=1).tolist());qs.append(qualified(m['physical']))
        for key,error in m['errors'].items():assert error<=(1e-6 if key=='unmasked' else 1e-5)
        sums=np.zeros((2,w.shape[1]))
        for p,v in zip(a['paths'],d):sums[p['group']//2]+=v
        close(sums,case['endpoint_sums']);defined=min(np.linalg.norm(sums,axis=1))>1e-12
        assert defined==(case['rotation'] is not None)
        if defined:
            r=case['rotation'];focal=locked['focal_name'];side=int(focal.split('/')[0]);other=1-side
            assert r['event']==case['event'] and r['focal_name']==focal and r['rotated_endpoint']==other
            for arm,sign in [('high',1),('low',-1)]:
                z=r['contexts'][arm];error=z['errors'];assert error['gram_relative_error']<=1e-10 and error['cast_norm_relative_error']<=1e-5
                assert error['native_clamps']<=1e-5 and error['unmasked_identity']<=1e-6
                original=np.array(error['original_endpoint_sum']);changed=np.array(error['rotated_endpoint_sum'])
                close(original,sums[other]);close(np.linalg.norm(original),np.linalg.norm(changed),tol=1e-10)
                target=sign*sums[side]/np.linalg.norm(sums[side]);close(changed/np.linalg.norm(changed),target,tol=1e-10)
                qualified(z['physical'])
            high,low=[r['contexts'][k]['physical'] for k in ('high','low')]
            close(high['dp'],low['dp'],tol=1e-6);assert r['focal_effect_invariance_error']<=1e-6
            rotation.append(int(high['qualified'])-int(low['qualified']))
    result={'roles':{g:{'defined_queries':len(v),'negative_fraction':float(np.mean([r['negative_fraction'] for r in v])) if v else None,
                          'mean_cosine':float(np.mean([r['mean_cosine'] for r in v])) if v else None} for g,v in groups.items()},
            'qualified_fraction':float(np.mean(qs)),'readout_norm_median':float(np.median(norms)),
            'rotation_defined':len(rotation),'rotation_contrast':float(np.mean(rotation)) if rotation else None}
    return result

def native_replay(frozen,locked,saved):
    from sampling_cliff import exact_cancellation as exact
    from sampling_cliff.history_prediction import _probe
    from sampling_cliff.gate_clock import capture_gate
    from sampling_cliff.path_direction import local_changes
    probe=_probe(locked['probe']);event=locked['event'];old=capture_gate(frozen,probe,locked['windows'],probe.crossing_outside_time)
    changes=local_changes(frozen,old,[event])[event];paths=exact.physical_paths(old,event,changes)
    def partial(delta,complement):
        result=[torch.zeros_like(x) for x in delta]
        for p in paths:
            if (p['name']==locked['focal_name'])!=complement:result[p['group']][p['row']]=delta[p['group']][p['row']]
        return result
    def score(delta):
        inputs=exact.route_inputs(frozen,old,event,delta)
        return old['logit']-exact.native_clamped_score(frozen,probe,locked['windows'],probe.crossing_outside_time,old,event,inputs)
    for delta,key in [(None,'d0'),(partial(changes,False),'dp'),(partial(changes,True),'dc'),(changes,'da')]:close(score(delta),saved['measurement']['physical'][key],tol=1e-5)
    if saved['rotation'] is not None:
        side=1-int(locked['focal_name'].split('/')[0]);sums=np.array(saved['endpoint_sums']);target=sums[1-side]/np.linalg.norm(sums[1-side])
        selected=[p for p in paths if p['group']//2==side];matrix=np.stack([changes[p['group']][p['row']].double().numpy() for p in selected]);unit=matrix.sum(0);unit/=np.linalg.norm(unit)
        for arm,sign in [('high',1),('low',-1)]:
            v=unit-sign*target;den=v@v;moved=matrix@(np.eye(len(v))-2*np.outer(v,v)/den) if den>1e-24 else matrix.copy()
            close(matrix@matrix.T,moved@moved.T,tol=1e-10);changed=[x.clone() for x in changes]
            for p,x in zip(selected,moved):changed[p['group']][p['row']]=torch.from_numpy(x.astype(np.float32))
            for delta,key in [(partial(changed,False),'dp'),(partial(changed,True),'dc'),(changed,'da')]:close(score(delta),saved['rotation']['contexts'][arm]['physical'][key],tol=1e-5)


def main():
    from sampling_cliff.history_prediction import _load
    locked=load(RESULTS/'tgat_training_origin_lock.json')
    for p,digest in locked['provenance'].items():assert sha(ROOT/p)==digest,p
    analysis={'datasets':{}};native_checks=0;role_cases=0;checkpoints=0
    for ds in ('wikipedia','reddit'):
        config,data,frozen=_load(ds);frame=data.events;plan=load(RESULTS/f'{ds}_training_origin_plan.json')
        assert sha(RESULTS/f'{ds}_training_origin_plan.json')==locked['datasets'][ds]['plan_sha256']
        q70,q85=np.quantile(frame.ts,[.7,.85]);close([q70,q85],[plan['split']['q70'],plan['split']['q85']])
        pool=sorted(set(frame.loc[frame.ts>q70,'u'])|set(frame.loc[frame.ts>q70,'i']));n=int(.1*len(set(frame.u)|set(frame.i)))
        withheld=sorted(random.Random(2020).sample(pool,n));assert withheld==plan['split']['withheld_nodes']
        train=frame[(frame.ts<=q70)&~frame.u.isin(withheld)&~frame.i.isin(withheld)]
        assert train.idx.tolist()==plan['split']['train_event_ids']
        old=load(RESULTS/f'{ds}_cancellation_condition_features.json')['cases'];expected=[]
        for p in old:
            options=[]
            for event in p['panel']:
                paths=p['events'][str(event)]['paths'];left=[z for z in paths if z['group']<2];right=[z for z in paths if z['group']>=2]
                if left and right and {z['group']%2 for z in left}&{z['group']%2 for z in right}:
                    options.append((-min(len(left),len(right)),-len(paths),event,paths))
            if options:
                _,_,event,paths=min(options,key=lambda x:x[:3]);expected.append((p,event,min(paths,key=lambda z:(z['group'],z['row']))['name']))
                if len(expected)==32:break
        assert len(expected)==32
        for (p,event,focal),c in zip(expected,plan['cases']):assert p['probe']==c['probe'] and p['windows'][0]==c['windows'] and event==c['event'] and focal==c['focal_name']
        for split,p in plan['performance'].items():
            rows=frame.iloc[np.array(p['event_ids'])-1];assert len(rows)==512
            assert np.all(rows.ts>q70) and np.all(rows.ts<=q85) if split=='validation' else np.all(rows.ts>q85)
            assert not set(rows.idx)&set(train.idx)
        source=load(RESULTS/f'{ds}_training_origin_diagnostics.json');assert source['lock_sha256']==sha(RESULTS/'tgat_training_origin_lock.json')
        assert datetime.fromisoformat(source['started_at'])>datetime.fromisoformat(locked['created_at'])
        for p,digest in source['checkpoint_sources'].items():assert sha(ROOT/p)==digest
        per_seed=[];trajectory_metrics={}
        for seed in SEEDS:
            sched=plan['schedules'][str(seed)];assert sha(ROOT/sched['path'])==sched['sha256'];batch=np.load(ROOT/sched['path'])
            assert batch['positions'].shape==(1024,512)
            for ids,neg,y in zip(batch['positions'],batch['negative_destinations'],batch['shuffled_labels']):
                active=ids[ids>=0];size=len(active);assert 0<size<=512 and len(set(active))==size and max(active)<len(train)
                assert set(neg[:size])<=set(train.i) and np.sum(y[:2*size])==size and set(y[:2*size])<=set((0,1)) and np.all(y[2*size:]==-1)
            init=None;rngs={}
            for arm in ('normal','shuffled'):
                directory=RUN/f'{ds}_{seed}_{arm}';tr=load(directory/'trajectory.json');assert tr['lock_sha256']==sha(RESULTS/'tgat_training_origin_lock.json')
                assert datetime.fromisoformat(tr['started_at'])>datetime.fromisoformat(locked['created_at'])
                assert tr['cuda_peak_allocated_bytes']<=8*1024**3 and len(tr['updates'])==1024
                if init is None:init=tr['initial_parameters_sha256']
                assert init==tr['initial_parameters_sha256'];rows={}
                for i,r in enumerate(tr['updates']):
                    assert r['step']==i+1 and r['batch_size']==sum(batch['positions'][i]>=0)
                    assert np.isfinite(r['loss']) and np.isfinite(r['gradient_norm'])
                for step in STEPS:
                    saved=tr['checkpoints'][str(step)];assert sha(ROOT/saved['path'])==saved['sha256']
                    state=torch.load(ROOT/saved['path'],map_location='cpu',weights_only=False);assert state['step']==step and tensor_digest(state['model'])==saved['parameters_sha256']
                    if step==0:assert tensor_digest(state['model'])==init and not state['optimizer']['state']
                    for group in state['optimizer']['param_groups']:assert group['lr']==.0001
                    for value in state['optimizer']['state'].values():assert float(value['step'])==step
                    cpu_rng,cuda_rng=state['torch_rng'],state['cuda_rng'];key=str(step)
                    if arm=='normal':rngs[key]=(cpu_rng,cuda_rng)
                    else:
                        assert torch.equal(cpu_rng,rngs[key][0]) and all(torch.equal(a,b) for a,b in zip(cuda_rng,rngs[key][1]))
                    out=source['trajectories'][f'{seed}/{arm}'][key];own=analyze_cases(out['cases'],plan);role_cases+=32;checkpoints+=1
                    check_tree(own,out['summary'])
                    for split,perf in out['performance'].items():
                        assert perf==saved['performance'][split];pos=np.array(perf['positive_probabilities']);neg=np.array(perf['negative_probabilities'])
                        assert len(pos)==len(neg)==512;close(np.mean((pos[:,None]>neg)+.5*(pos[:,None]==neg)),perf['auroc'])
                    frozen.model.load_state_dict(state['model'])
                    for c,s in zip(plan['cases'][:2],out['cases'][:2]):native_replay(frozen,c,s);native_checks+=1
                    rows[key]={'summary':own,'validation_auc':out['performance']['validation']['auroc'],'test_auc':out['performance']['test']['auroc']}
                trajectory_metrics[f'{seed}/{arm}']=rows
            assert source['trajectories'][f'{seed}/normal']['0']==source['trajectories'][f'{seed}/shuffled']['0']
            normal=trajectory_metrics[f'{seed}/normal'];shuffled=trajectory_metrics[f'{seed}/shuffled'];r=normal['1024']['summary'];s=shuffled['1024']['summary'];initial=normal['0']['summary']
            per_seed.append({'seed':seed,'normal_validation_auc':normal['1024']['validation_auc'],'shuffled_validation_auc':shuffled['1024']['validation_auc'],
                'initial_R':initial['roles']['cross_same_role']['negative_fraction'],'normal_R':r['roles']['cross_same_role']['negative_fraction'],'shuffled_R':s['roles']['cross_same_role']['negative_fraction'],
                'paired_R_difference':r['roles']['cross_same_role']['negative_fraction']-s['roles']['cross_same_role']['negative_fraction'],
                'initial_qualified_fraction':initial['qualified_fraction'],'normal_qualified_fraction':r['qualified_fraction'],'shuffled_qualified_fraction':s['qualified_fraction'],
                'normal_rotation_defined':r['rotation_defined'],'normal_rotation_contrast':r['rotation_contrast'],
                'coverage_gate':all(trajectory_metrics[f'{seed}/{arm}'][str(step)]['summary']['roles']['cross_same_role']['defined_queries']>=24 for arm in ('normal','shuffled') for step in (0,1024))})
        ref=source['released_reference'];check_tree(analyze_cases(ref['cases'],plan),ref['summary']);role_cases+=32
        for perf in ref['performance'].values():
            pos=np.array(perf['positive_probabilities']);neg=np.array(perf['negative_probabilities'])
            close(np.mean((pos[:,None]>neg)+.5*(pos[:,None]==neg)),perf['auroc'])
        performance_gate=all(r['normal_validation_auc']>=.75 and r['normal_validation_auc']-r['shuffled_validation_auc']>=.10 for r in per_seed)
        amplification=(performance_gate and all(r['coverage_gate'] and r['normal_R']>=.7 and r['paired_R_difference']>0 for r in per_seed) and np.mean([r['paired_R_difference'] for r in per_seed])>=.15)
        created=amplification and all(r['normal_R']-r['initial_R']>=.20 for r in per_seed)
        functional=all(r['normal_qualified_fraction']-r['initial_qualified_fraction']>=.10 and r['normal_qualified_fraction']-r['shuffled_qualified_fraction']>=.10 for r in per_seed)
        when=(all(r['normal_rotation_defined']>=24 and r['normal_rotation_contrast'] is not None and r['normal_rotation_contrast']>0 for r in per_seed) and np.mean([r['normal_rotation_contrast'] for r in per_seed])>=.05)
        analysis['datasets'][ds]={'per_seed':per_seed,'trajectory_metrics':trajectory_metrics,'released_reference':ref['summary'],'performance_gate':bool(performance_gate),'amplification_gate':bool(amplification),'created_gate':bool(created),'functional_gate':bool(functional),'when_gate':bool(when)}
        print(json.dumps({'audited':ds,'per_seed':per_seed,'amplification_gate':bool(amplification),'created_gate':bool(created),'functional_gate':bool(functional),'when_gate':bool(when)}),flush=True)
    for key in ('amplification','created','functional','when'):analysis[key+'_result']='PASS' if all(d[key+'_gate'] for d in analysis['datasets'].values()) else 'FAIL'
    for name,value in [('tgat_training_origin_analysis.json',analysis),('tgat_training_origin_audit.json',{'status':'PASS','native_replays':native_checks,'role_cases_recomputed':role_cases,'checkpoints_audited':checkpoints,'script_sha256':sha(Path(__file__))})]:
        p=RESULTS/name;assert not p.exists();p.write_text(json.dumps(value,indent=2)+'\n')
    print(json.dumps({k:v for k,v in analysis.items() if k!='datasets'},indent=2));print('Independent training-origin audit PASS')


if __name__=='__main__':main()

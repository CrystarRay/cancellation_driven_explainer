"""Frozen paired early-training trajectories and fixed-query mechanism diagnostics."""
from __future__ import annotations
import argparse
from datetime import datetime,timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import random
import tarfile
import time
from types import SimpleNamespace

import numpy as np
import torch

from sampling_cliff.data import load_config,load_dataset
from sampling_cliff.model import _load_qiea_classes,build_neighbor_finder,sha256_file
from sampling_cliff.history_prediction import _probe
from sampling_cliff import balance_intervention as intervention
from sampling_cliff.tgat_why import _save

ROOT=Path(__file__).resolve().parents[4];BASE=ROOT/'explore_outputs/tgnn_mechanism_discovery';RESULTS=BASE/'results'
RUN=Path(__file__).resolve().parent;PROTOCOL=BASE/'PREREG_TGAT_TRAINING_ORIGIN.md';LOCK=RESULTS/'tgat_training_origin_lock.json'
SEEDS=(101,202,303);STEPS=(0,1,8,64,256,1024);UPDATES=1024;BATCH=512


def setup(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False


def data_for(dataset):
    config=load_config(ROOT/f'configs/{dataset}_full_panel.yaml');data=load_dataset(config,ROOT)
    ngh,cls=_load_qiea_classes(ROOT/'vendor/qiea');return config,data,ngh,cls


def split_frame(events):
    q70,q85=np.quantile(events.ts,[.7,.85]);later=events[events.ts>q70]
    nodes=sorted(set(events.u)|set(events.i));pool=sorted(set(later.u)|set(later.i))
    withheld=sorted(random.Random(2020).sample(pool,int(.1*len(nodes))))
    mask=(events.ts<=q70)&~events.u.isin(withheld)&~events.i.isin(withheld)
    return events[mask].copy(),{'q70':float(q70),'q85':float(q85),'withheld_nodes':withheld,'train_event_ids':events.loc[mask,'idx'].tolist()}


def schedule(train,seed):
    rng=np.random.default_rng(seed);label_rng=np.random.default_rng(seed+100000)
    positions=np.full((UPDATES,BATCH),-1,dtype=np.int64);neg=np.zeros_like(positions)
    labels=np.full((UPDATES,2*BATCH),-1,dtype=np.int8);pool=np.unique(train.i);step=0
    while step<UPDATES:
        order=rng.permutation(len(train))
        for start in range(0,len(train),BATCH):
            ids=order[start:start+BATCH];n=len(ids);positions[step,:n]=ids;neg[step,:n]=rng.choice(pool,n)
            labels[step,:2*n]=label_rng.permutation(np.r_[np.ones(n,dtype=np.int8),np.zeros(n,dtype=np.int8)])
            step+=1
            if step==UPDATES:break
    return {'positions':positions,'negative_destinations':neg,'shuffled_labels':labels}


def select_cases(plans):
    chosen=[]
    for p in plans:
        candidates=[]
        for event in p['panel']:
            paths=p['events'][str(event)]['paths'];counts=[sum(x['group']//2==s for x in paths) for s in (0,1)]
            shared=any(any(x['group']==r for x in paths) and any(x['group']==r+2 for x in paths) for r in (0,1))
            if min(counts)>0 and shared:candidates.append(((-min(counts),-sum(counts),event),paths,counts))
        if not candidates:continue
        (_,_,event),paths,counts=min(candidates,key=lambda x:x[0]);focal=min(paths,key=lambda x:(x['group'],x['row']))['name']
        chosen.append({'probe':p['probe'],'windows':p['windows'][0],'event':event,'focal_name':focal,'paths':paths,'endpoint_counts':counts})
        if len(chosen)==32:break
    if len(chosen)!=32:raise RuntimeError('Insufficient fixed membership-only mechanism cases')
    return chosen


def performance_cases(events,split):
    result={};rng=np.random.default_rng(20261015);pool=np.unique(events.i)
    for name,mask in [('validation',(events.ts>split['q70'])&(events.ts<=split['q85'])),('test',events.ts>split['q85'])]:
        ids=events.loc[mask,'idx'].tolist();ids.sort(key=lambda e:hashlib.sha256(f'origin:{name}:{e}'.encode()).hexdigest())
        ids=ids[:512];result[name]={'event_ids':ids,'negative_destinations':rng.choice(pool,len(ids)).tolist()}
    return result


def science_hashes():
    files=[PROTOCOL,*[RUN/name for name in ('experiment.py','audit.py','test_checks.py','command.sh','train_array.sh','idea_card.md','variant_spec.json','upstream_learn_edge.py.txt','upstream_train.sh.txt')],
           *sorted((ROOT/'src/sampling_cliff').glob('*.py')),*sorted((ROOT/'vendor').rglob('*.py')),
           BASE/'runs/tgat_history_coherence/experiment.py']
    for ds in ('wikipedia','reddit'):
        config=load_config(ROOT/f'configs/{ds}_full_panel.yaml');files.append(ROOT/f'configs/{ds}_full_panel.yaml')
        files += [ROOT/config['paths'][name] for name in ('events','node_features','edge_features','checkpoint')]
        files.append(RESULTS/f'{ds}_cancellation_condition_features.json')
    return {str(p.relative_to(ROOT)):sha256_file(p) for p in files}


def prepare():
    if LOCK.exists():raise RuntimeError('Never overwrite training lock')
    result={'created_at':datetime.now(timezone.utc).isoformat(),'protocol_sha256':sha256_file(PROTOCOL),'datasets':{}}
    for ds in ('wikipedia','reddit'):
        _,data,_,_=data_for(ds);train,split=split_frame(data.events)
        cases=select_cases(json.loads((RESULTS/f'{ds}_cancellation_condition_features.json').read_text())['cases'])
        record={'split':split,'cases':cases,'performance':performance_cases(data.events,split),'schedules':{}}
        for seed in SEEDS:
            p=RUN/f'{ds}_{seed}_schedule.npz'
            if p.exists():raise RuntimeError('Never overwrite schedule')
            np.savez_compressed(p,**schedule(train,seed));record['schedules'][str(seed)]={'path':str(p.relative_to(ROOT)),'sha256':sha256_file(p)}
        p=RESULTS/f'{ds}_training_origin_plan.json';_save(p,record)
        result['datasets'][ds]={'plan_sha256':sha256_file(p),'mechanism_queries':len(cases),'training_events':len(train)}
    result['provenance']=science_hashes();_save(LOCK,result)
    with tarfile.open(RUN/'locked_sources.tar.gz','w:gz') as archive:
        for relative in result['provenance']:
            p=ROOT/relative
            if p.suffix not in ('.csv','.npy','.pth'):archive.add(p,arcname=relative)
    print(json.dumps({k:v for k,v in result.items() if k!='provenance'},indent=2))


def read_plan(dataset):
    locked=json.loads(LOCK.read_text())
    for relative,digest in locked['provenance'].items():
        if sha256_file(ROOT/relative)!=digest:raise RuntimeError(f'Frozen scientific input changed:{relative}')
    p=RESULTS/f'{dataset}_training_origin_plan.json'
    if sha256_file(p)!=locked['datasets'][dataset]['plan_sha256']:raise RuntimeError('Training plan changed')
    plan=json.loads(p.read_text())
    for s in plan['schedules'].values():
        if sha256_file(ROOT/s['path'])!=s['sha256']:raise RuntimeError('Frozen training schedule changed')
    return plan


def make_model(cls,finder,data,device):
    return cls(finder,data.node_features,data.edge_features,device=device,num_layers=2,n_head=2,num_neighbors=10,drop_out=.1).to(device)


def parameter_digest(model):
    h=hashlib.sha256()
    for name,value in sorted(model.state_dict().items()):h.update(name.encode());h.update(value.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def auc(labels,scores):
    labels=np.array(labels,dtype=bool);scores=np.array(scores);neg=np.sort(scores[~labels]);pos=scores[labels]
    return float(np.mean((np.searchsorted(neg,pos,'left')+np.searchsorted(neg,pos,'right'))/2)/len(neg))


def performance(model,full_finder,events,cases):
    old=model.ngh_finder;model.ngh_finder=full_finder;model.eval();result={}
    try:
        with torch.no_grad():
            for name,case in cases.items():
                rows=events.iloc[np.array(case['event_ids'])-1];scores=[]
                for start in range(0,len(rows),128):
                    r=rows.iloc[start:start+128];negative=np.array(case['negative_destinations'][start:start+len(r)])
                    p,n=model.contrast(r.u.to_numpy(),r.i.to_numpy(),negative,r.ts.to_numpy())
                    scores.append((p.cpu().tolist(),n.cpu().tolist()))
                pos=[v for p,_ in scores for v in p];neg=[v for _,n in scores for v in n]
                result[name]={'positive_probabilities':pos,'negative_probabilities':neg,'auroc':auc([1]*len(pos)+[0]*len(neg),pos+neg)}
    finally:model.ngh_finder=old
    return result


def train_pair(dataset,seed):
    plan=read_plan(dataset);config,data,ngh,cls=data_for(dataset);train,_=split_frame(data.events)
    train_finder=build_neighbor_finder(train,ngh);full_finder=build_neighbor_finder(data.events,ngh)
    schedule_file=plan['schedules'][str(seed)];batches=np.load(ROOT/schedule_file['path'])
    device=torch.device('cuda:0');initial=None
    for arm in ('normal','shuffled'):
        directory=RUN/f'{dataset}_{seed}_{arm}'
        if directory.exists():raise RuntimeError('Never overwrite training trajectory')
        directory.mkdir();setup(seed);model=make_model(cls,train_finder,data,device);opt=torch.optim.Adam(model.parameters(),lr=.0001)
        digest=parameter_digest(model)
        if initial is None:initial=digest
        if initial!=digest:raise RuntimeError('Paired initializations differ')
        record={'dataset':dataset,'seed':seed,'arm':arm,'lock_sha256':sha256_file(LOCK),'initial_parameters_sha256':digest,
                'started_at':datetime.now(timezone.utc).isoformat(),'updates':[],'checkpoints':{}}
        def checkpoint(step):
            p=directory/f'step{step}.pth';torch.save({'model':model.state_dict(),'optimizer':opt.state_dict(),'torch_rng':torch.get_rng_state(),
                'cuda_rng':torch.cuda.get_rng_state_all(),'numpy_rng':np.random.get_state(),'python_rng':random.getstate(),'step':step},p)
            record['checkpoints'][str(step)]={'path':str(p.relative_to(ROOT)),'sha256':sha256_file(p),'parameters_sha256':parameter_digest(model),
                'performance':performance(model,full_finder,data.events,plan['performance'])}
        checkpoint(0);start=time.monotonic()
        for index in range(UPDATES):
            ids=batches['positions'][index];ids=ids[ids>=0];rows=train.iloc[ids];n=len(ids)
            # Shared per-update RNG makes dropout identical across paired objectives.
            torch.manual_seed(seed*100000+index);model.train();model.ngh_finder=train_finder;opt.zero_grad(set_to_none=True)
            pos,neg=model.contrast(rows.u.to_numpy(),rows.i.to_numpy(),batches['negative_destinations'][index,:n],rows.ts.to_numpy())
            target=np.r_[np.ones(n),np.zeros(n)] if arm=='normal' else batches['shuffled_labels'][index,:2*n]
            y=torch.tensor(target,dtype=torch.float32,device=device)
            loss=torch.nn.functional.binary_cross_entropy(pos,y[:n])+torch.nn.functional.binary_cross_entropy(neg,y[n:])
            loss.backward();norm=float(torch.sqrt(sum(p.grad.detach().square().sum() for p in model.parameters() if p.grad is not None)))
            if not torch.isfinite(loss) or not np.isfinite(norm):raise RuntimeError('Nonfinite training')
            opt.step();record['updates'].append({'step':index+1,'batch_size':n,'loss':float(loss.detach()),'gradient_norm':norm})
            if index+1 in STEPS:
                checkpoint(index+1);print(json.dumps({'dataset':dataset,'seed':seed,'arm':arm,'step':index+1,'seconds':time.monotonic()-start}),flush=True)
        record.update(elapsed_seconds=time.monotonic()-start,cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(),hardware=torch.cuda.get_device_name())
        if record['cuda_peak_allocated_bytes']>8*1024**3:raise RuntimeError('CUDA budget exceeded')
        _save(directory/'trajectory.json',record);del model,opt;torch.cuda.empty_cache()


def role_metrics(affine):
    w=np.array(affine['weights']);paths=affine['paths'];groups={k:[] for k in ('cross_same_role','within_same_role','cross_different_role','within_different_role')}
    for i,p in enumerate(paths):
        for j in range(i+1,len(paths)):
            q=paths[j];den=float(np.linalg.norm(w[i])*np.linalg.norm(w[j]))
            if den<=1e-12:continue
            name=('cross' if p['group']//2!=q['group']//2 else 'within')+('_same_role' if p['group']%2==q['group']%2 else '_different_role')
            groups[name].append(float(w[i]@w[j]/den))
    return {k:{'pairs':len(v),'negative_fraction':float(np.mean(np.array(v)<0)) if v else None,'mean_cosine':float(np.mean(v)) if v else None} for k,v in groups.items()}


def diagnostic_case(frozen,case,coherence):
    event=case['event'];probe=_probe(case['probe']);row=intervention.measure(frozen,probe,case['windows'],event,case['focal_name'])
    sums=np.zeros((2,len(row['affine']['weights'][0])))
    for p,d in zip(row['affine']['paths'],row['affine']['deltas']):sums[p['group']//2]+=d
    rotation=None
    if min(np.linalg.norm(sums,axis=1))>1e-12:
        rotation_case={'probe':case['probe'],'windows':case['windows'],'events':{str(event):{'focal_name':case['focal_name'],'endpoint_sums':sums.tolist()}}}
        rotation=coherence.rotation_effects(frozen,rotation_case,event)
    return {'target_event_id':probe.target.event_id,'event':event,'measurement':row,'roles':role_metrics(row['affine']),
            'endpoint_sums':sums.tolist(),'rotation':rotation}


def summarize(cases):
    roles={}
    for group in ('cross_same_role','within_same_role','cross_different_role','within_different_role'):
        defined=[r['roles'][group] for r in cases if r['roles'][group]['pairs']]
        roles[group]={'defined_queries':len(defined),'negative_fraction':float(np.mean([r['negative_fraction'] for r in defined])) if defined else None,
                      'mean_cosine':float(np.mean([r['mean_cosine'] for r in defined])) if defined else None}
    rot=[r['rotation'] for r in cases if r['rotation'] is not None]
    return {'roles':roles,'qualified_fraction':float(np.mean([r['measurement']['physical']['qualified'] for r in cases])),
            'readout_norm_median':float(np.median([np.linalg.norm(w) for r in cases for w in r['measurement']['affine']['weights']])),
            'rotation_defined':len(rot),'rotation_contrast':float(np.mean([int(r['contexts']['high']['physical']['qualified'])-int(r['contexts']['low']['physical']['qualified']) for r in rot])) if rot else None}


def diagnose(dataset):
    plan=read_plan(dataset);_,data,ngh,cls=data_for(dataset);full_finder=build_neighbor_finder(data.events,ngh);setup(101)
    spec=importlib.util.spec_from_file_location('locked_coherence',BASE/'runs/tgat_history_coherence/experiment.py');coherence=importlib.util.module_from_spec(spec);spec.loader.exec_module(coherence)
    model=make_model(cls,full_finder,data,torch.device('cpu'));model.eval()
    for p in model.parameters():p.requires_grad_(False)
    frozen=SimpleNamespace(model=model,device=torch.device('cpu'),num_layers=2,num_neighbors=10,neighbor_finder=full_finder)
    output=RESULTS/f'{dataset}_training_origin_diagnostics.json'
    if output.exists():raise RuntimeError('Never overwrite training diagnostics')
    result={'dataset':dataset,'lock_sha256':sha256_file(LOCK),'started_at':datetime.now(timezone.utc).isoformat(),'trajectories':{},'checkpoint_sources':{}}
    for seed in SEEDS:
        for arm in ('normal','shuffled'):
            directory=RUN/f'{dataset}_{seed}_{arm}';trajectory=json.loads((directory/'trajectory.json').read_text());rows={}
            assert trajectory['lock_sha256']==sha256_file(LOCK)
            for step in STEPS:
                stored=trajectory['checkpoints'][str(step)];path=ROOT/stored['path']
                if sha256_file(path)!=stored['sha256']:raise RuntimeError('Checkpoint changed')
                model.load_state_dict(torch.load(path,map_location='cpu',weights_only=False)['model'])
                if parameter_digest(model)!=stored['parameters_sha256']:raise RuntimeError('Parameter digest differs')
                cases=[diagnostic_case(frozen,c,coherence) for c in plan['cases']]
                rows[str(step)]={'cases':cases,'summary':summarize(cases),'performance':stored['performance']}
                print(json.dumps({'stage':'mechanism','dataset':dataset,'seed':seed,'arm':arm,'step':step,'summary':rows[str(step)]['summary']}),flush=True)
            result['trajectories'][f'{seed}/{arm}']=rows;result['checkpoint_sources'][str((directory/'trajectory.json').relative_to(ROOT))]=sha256_file(directory/'trajectory.json')
    config=load_config(ROOT/f'configs/{dataset}_full_panel.yaml');model.load_state_dict(torch.load(ROOT/config['paths']['checkpoint'],map_location='cpu',weights_only=True))
    cases=[diagnostic_case(frozen,c,coherence) for c in plan['cases']];result['released_reference']={'cases':cases,'summary':summarize(cases),'performance':performance(model,full_finder,data.events,plan['performance'])}
    _save(output,result)


def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=('prepare','train','diagnose'));p.add_argument('--dataset',choices=('wikipedia','reddit'));p.add_argument('--seed',type=int,choices=SEEDS);args=p.parse_args()
    if args.stage=='prepare':prepare()
    elif args.stage=='train':train_pair(args.dataset,args.seed)
    else:diagnose(args.dataset)


if __name__=='__main__':main()

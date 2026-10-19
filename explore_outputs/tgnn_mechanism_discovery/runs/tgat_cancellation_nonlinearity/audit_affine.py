"""Re-derive affine coefficients analytically from native captures, without new replay code."""
from pathlib import Path
import hashlib
import json

import numpy as np
import torch

from sampling_cliff import cancellation_channels as old
from sampling_cliff import exact_cancellation as exact
from sampling_cliff.gate_clock import capture_gate
from sampling_cliff.history_prediction import _load,_probe
from sampling_cliff.path_direction import local_changes

BASE=Path(__file__).resolve().parents[2]
RESULTS=BASE/'results'


def native_anchor(frozen,probe,windows,baseline,event,inputs,reference):
    layer=frozen.model.attn_model_list[-1]
    traced={'z':[],'norm':[],'merger':[],'decoder':[]}
    handles=[layer.multi_head_target.layer_norm.register_forward_pre_hook(
                 lambda _m,args:traced['z'].append(args[0].detach().clone())),
             layer.multi_head_target.layer_norm.register_forward_hook(
                 lambda _m,_args,value:traced['norm'].append(value.detach().clone())),
             layer.merger.act.register_forward_pre_hook(
                 lambda _m,args:traced['merger'].append(args[0].detach().clone())),
             frozen.model.affinity_score.act.register_forward_pre_hook(
                 lambda _m,args:traced['decoder'].append(args[0].detach().clone()))]
    try:score=old.native_score(frozen,probe,windows,baseline,event,inputs,reference,7)
    finally:
        for handle in handles:handle.remove()
    assert [len(traced[k]) for k in ('z','norm','merger','decoder')]==[2,2,2,1]
    return score,traced


def analytic(frozen,traced):
    layer=frozen.model.attn_model_list[-1]
    decoder=frozen.model.affinity_score
    merger=layer.merger
    g_emb=(decoder.fc2.weight*(traced['decoder'][0]>0))@decoder.fc1.weight
    width=merger.fc2.out_features
    norm_width=layer.multi_head_target.layer_norm.weight.numel()
    coeffs=[]
    for side in range(2):
        g=g_emb[:,side*width:(side+1)*width]
        g=((g@merger.fc2.weight)*(traced['merger'][side]>0))@merger.fc1.weight
        z=traced['z'][side]
        ln=layer.multi_head_target.layer_norm
        scale=torch.rsqrt(z.var(-1,unbiased=False,keepdim=True)+ln.eps)*ln.weight
        coeffs += [g[:,:norm_width].unsqueeze(1)*scale,g[:,norm_width:]]
    return coeffs


def state(frozen,ref,alt,dynamic):
    mh=frozen.model.attn_model_list[-1].multi_head_target
    result=[]
    for a,b in zip(ref,alt):
        alpha=b['alpha'] if dynamic else a['alpha']
        batch,length=b['query'].shape[:2]
        weighted=torch.bmm(alpha,b['value']).view(mh.n_head,batch,length,mh.d_v)
        weighted=weighted.permute(1,2,0,3).contiguous().view(batch,length,-1)
        result += [mh.dropout(mh.fc(weighted))+b['query'],b['root']]
    return result


def main():
    maximum=0.;norm_error=0.;records=[]
    for dataset in ('wikipedia','reddit'):
        _,_,frozen=_load(dataset)
        plans=json.loads((RESULTS/f'{dataset}_cancellation_channels_plans.json').read_text())
        for split in ('development','replication'):
            outcomes=json.loads((RESULTS/f'{dataset}_cancellation_nonlinearity_{split}_outcomes.json').read_text())
            for index,plan in enumerate(plans[split][:2]):
                probe=_probe(plan['probe'])
                for context,windows in zip(('old','new'),plan['windows']):
                    baseline=capture_gate(frozen,probe,windows,probe.crossing_outside_time)
                    changes=local_changes(frozen,baseline,plan['panel'])
                    for event in plan['panel']:
                        row=outcomes['cases'][index]['contexts'][context][str(event)]
                        inputs=exact.route_inputs(frozen,baseline,event)
                        ref=old.project(frozen,inputs)
                        score,trace=native_anchor(frozen,probe,windows,baseline,event,inputs,ref)
                        assert abs(baseline['logit']-score-row['modes']['dynamic_attention']['cells']['0']['d0'])<=1e-5
                        coeffs=analytic(frozen,trace)
                        ref_coords=[]
                        for side in range(2):ref_coords += [trace['z'][side],inputs[side]['src']]
                        paths=exact.physical_paths(baseline,event,changes[event])
                        focal=plan['events'][str(event)]['focal_name']
                        deltas={'p':exact.packet_partition(changes[event],paths,focal),
                                'c':exact.packet_partition(changes[event],paths,focal,True),'a':changes[event]}
                        projected={k:old.project(frozen,exact.route_inputs(frozen,baseline,event,v)) for k,v in deltas.items()}
                        norm=float(torch.sqrt(sum(v.square().sum() for v in coeffs)))
                        for mode in ('dynamic_attention','fixed_attention'):
                            stored=row['modes'][mode]
                            norm_error=max(norm_error,abs(norm-stored['coefficient_norm']))
                            assert abs(norm-stored['coefficient_norm'])<=1e-5*(1+norm)
                            effects={}
                            for subset,alt in projected.items():
                                coords=state(frozen,ref,alt,mode=='dynamic_attention')
                                effect=float(sum((g*(a-b)).sum() for g,a,b in zip(coeffs,ref_coords,coords)))
                                effects[subset]=effect
                                maximum=max(maximum,abs(effect-stored['affine_projected_effects'][subset]),abs(effect-stored['cells']['7']['e'+subset]))
                            records.append({'dataset':dataset,'split':split,'query':probe.target.event_id,'context':context,
                                            'event':event,'mode':mode,'analytic_projected_effects':effects})
        del frozen
    assert maximum<=1e-5,maximum
    result={'status':'PASS','readout_modes_checked':len(records),'maximum_projection_error':maximum,
            'maximum_coefficient_norm_error':norm_error,'records':records,
            'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (RESULTS/'tgat_cancellation_nonlinearity_affine_audit.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='records'},indent=2))

if __name__=='__main__':main()

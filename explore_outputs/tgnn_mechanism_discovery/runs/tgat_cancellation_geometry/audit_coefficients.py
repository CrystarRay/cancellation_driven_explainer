"""Independent autograd at actual hidden packets; no geometry coefficient code."""
from pathlib import Path
import hashlib
import json

import numpy as np
import torch

from sampling_cliff import cancellation_channels as channels
from sampling_cliff import cancellation_nonlinearity as nonlinear
from sampling_cliff import exact_cancellation as exact
from sampling_cliff.gate_clock import capture_gate
from sampling_cliff.history_prediction import _load,_probe
from sampling_cliff.path_direction import local_changes

BASE=Path(__file__).resolve().parents[2]
RESULTS=BASE/'results'


def packet_gradients(frozen,inputs,reference,anchor):
    mh=frozen.model.attn_model_list[-1].multi_head_target
    leaves=[];states=[]
    with torch.enable_grad():
        for side,state in enumerate(inputs):
            src=state['src'].detach().clone().requires_grad_(True)
            seq=state['value'].detach().clone().requires_grad_(True)
            leaves += [src,seq]
            token=torch.cat([seq,state['edge'],state['lag']],-1)
            batch,length=seq.shape[:2]
            value=mh.w_vs(token).view(batch,length,mh.n_head,mh.d_v)
            value=value.permute(2,0,1,3).contiguous().view(-1,length,mh.d_v)
            weighted=torch.bmm(reference[side]['alpha'],value).view(mh.n_head,batch,1,mh.d_v)
            weighted=weighted.permute(1,2,0,3).contiguous().view(batch,1,-1)
            query=torch.cat([src.unsqueeze(1),torch.zeros_like(src.unsqueeze(1)),state['src_t']],-1)
            states.append({'z':mh.dropout(mh.fc(weighted))+query,'root':src})
        score,_=nonlinear.readout(frozen,states,anchor,7,gradients=True)
        gradients=torch.autograd.grad(score,leaves)
    return [g.detach().cpu().numpy() for g in gradients]


def main():
    maximum=0.;delta_error=0.;packets=0;records=[]
    for dataset in ('wikipedia','reddit'):
        _,_,frozen=_load(dataset)
        plans=json.loads((RESULTS/f'{dataset}_cancellation_channels_plans.json').read_text())
        for split in ('development','replication'):
            out=json.loads((RESULTS/f'{dataset}_cancellation_geometry_{split}_outcomes.json').read_text())
            with np.load(Path(__file__).resolve().parents[4]/out['vectors_file']) as archive:
                vectors={name:archive[name] for name in ('weights','deltas')}
            for index,plan in enumerate(plans[split][:2]):
                probe=_probe(plan['probe'])
                for context,windows in zip(('old','new'),plan['windows']):
                    baseline=capture_gate(frozen,probe,windows,probe.crossing_outside_time)
                    changes=local_changes(frozen,baseline,plan['panel'])
                    for event in plan['panel']:
                        inputs=exact.route_inputs(frozen,baseline,event)
                        reference=channels.project(frozen,inputs)
                        boundary=nonlinear.boundary(frozen,reference,reference,6)
                        anchor=nonlinear.make_anchor(frozen,boundary)
                        grads=packet_gradients(frozen,inputs,reference,anchor)
                        row=out['cases'][index]['contexts'][context][str(event)]
                        for path in row['paths']:
                            g=grads[path['group']]
                            actual=g[path['row']] if path['group']%2==0 else g[0,path['row']]
                            stored=vectors['weights'][path['vector_index']]
                            err=float(np.max(np.abs(actual-stored)))
                            maximum=max(maximum,err)
                            delta=changes[event][path['group']][path['row']].double().numpy()
                            delta_error=max(delta_error,float(np.max(np.abs(delta-vectors['deltas'][path['vector_index']]))))
                            packets+=1
                        records.append({'dataset':dataset,'split':split,'query':probe.target.event_id,'context':context,'event':event,'packets':len(row['paths'])})
        del frozen
    assert maximum<=1e-5 and delta_error==0,(maximum,delta_error)
    result={'status':'PASS','readouts_checked':len(records),'packet_coefficients_checked':packets,
        'maximum_coefficient_error':maximum,'maximum_history_delta_error':delta_error,'records':records,
        'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (RESULTS/'tgat_cancellation_geometry_coefficient_audit.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='records'},indent=2))

if __name__=='__main__':main()

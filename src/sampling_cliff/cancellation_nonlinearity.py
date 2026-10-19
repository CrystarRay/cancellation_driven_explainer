"""Conditional LayerNorm/ReLU clamps and an exact affine cancellation test."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import subprocess
import tarfile
import time

import numpy as np
import torch

from . import cancellation_channels as channels
from . import exact_cancellation as exact
from .data import load_config
from .gate_clock import capture_gate
from .history_prediction import _load, _probe
from .model import sha256_file
from .path_direction import BASE, ROOT, local_changes
from .tgat_why import _save

RESULTS = BASE / 'results'
RUN = BASE / 'runs/tgat_cancellation_nonlinearity'
PROTOCOL = BASE / 'PREREG_TGAT_CANCELLATION_NONLINEARITY.md'
LOCK = RESULTS / 'tgat_cancellation_nonlinearity_lock.json'
MODES = {'dynamic_attention': 7, 'fixed_attention': 6}
ARMS = {'native': 0, 'freeze_ln': 1, 'freeze_merger_relu': 2, 'freeze_decoder_relu': 4,
        'freeze_ln_merger': 3, 'freeze_ln_decoder': 5, 'freeze_both_relus': 6, 'freeze_all': 7}


def boundary(frozen, reference, changed, channel_bits):
    mh = frozen.model.attn_model_list[-1].multi_head_target
    result = []
    with torch.no_grad():
        for ref, alt in zip(reference, changed):
            alpha = alt['alpha'] if channel_bits & 1 else ref['alpha']
            batch, length = alt['query'].shape[:2]
            output = torch.bmm(alpha, alt['value']).view(mh.n_head, batch, length, mh.d_v)
            output = output.permute(1, 2, 0, 3).contiguous().view(batch, length, -1)
            z = mh.dropout(mh.fc(output)) + alt['query']
            result.append({'z': z, 'root': alt['root']})
    return result


def make_anchor(frozen, states):
    layer = frozen.model.attn_model_list[-1]
    ln = layer.multi_head_target.layer_norm
    merger = layer.merger
    decoder = frozen.model.affinity_score
    sides, embeddings = [], []
    with torch.no_grad():
        for state in states:
            z, root = state['z'], state['root']
            norm = ln(z)
            pre = merger.fc1(torch.cat([norm.squeeze(1), root], dim=1))
            embedding = merger.fc2(merger.act(pre))
            embeddings.append(embedding)
            sides.append({'z': z.clone(), 'root': root.clone(), 'norm': norm,
                          'scale': torch.rsqrt(z.var(-1, unbiased=False, keepdim=True)+ln.eps)*ln.weight,
                          'merger_pre': pre, 'merger_gate': (pre>0).to(pre.dtype)})
        pre = decoder.fc1(torch.cat(embeddings, dim=1))
        logit = decoder.fc2(decoder.act(pre)).reshape(-1)[0]
    return {'sides': sides, 'decoder_pre': pre, 'decoder_gate': (pre>0).to(pre.dtype), 'logit': float(logit)}


def readout(frozen, states, anchor, bits, gradients=False):
    layer = frozen.model.attn_model_list[-1]
    embeddings, traces = [], []
    with torch.enable_grad() if gradients else torch.no_grad():
        for state, ref in zip(states, anchor['sides']):
            z, root = state['z'], state['root']
            norm = ref['norm']+(z-ref['z'])*ref['scale'] if bits & 1 else layer.multi_head_target.layer_norm(z)
            pre = layer.merger.fc1(torch.cat([norm.squeeze(1), root], dim=1))
            activation = pre*ref['merger_gate'] if bits & 2 else layer.merger.act(pre)
            embeddings.append(layer.merger.fc2(activation))
            traces.append(pre)
        decoder = frozen.model.affinity_score
        pre = decoder.fc1(torch.cat(embeddings, dim=1))
        activation = pre*anchor['decoder_gate'] if bits & 4 else decoder.act(pre)
        logit = decoder.fc2(activation).reshape(-1)[0]
    return logit, {'merger_pre': traces, 'decoder_pre': pre}


def coefficients(frozen, states, anchor):
    leaves = [{name: value.detach().clone().requires_grad_(True) for name,value in state.items()} for state in states]
    logit, _ = readout(frozen, leaves, anchor, 7, gradients=True)
    gradients = torch.autograd.grad(logit, [s[k] for s in leaves for k in ('z','root')])
    return [g.detach() for g in gradients]


def projection(coeffs, ref, changed):
    differences = [a[k]-b[k] for a,b in zip(ref,changed) for k in ('z','root')]
    return float(sum((g*d).sum() for g,d in zip(coeffs,differences)))


def monitors(states, anchor, trace):
    ln, merger = [], []
    for state, ref, pre in zip(states,anchor['sides'],trace['merger_pre']):
        std0 = ref['z'].std(-1,unbiased=False)
        std = state['z'].std(-1,unbiased=False)
        flips = int(((pre>0)!=(ref['merger_pre']>0)).sum())
        ln.append({'std_ratio': float((std/std0.clamp_min(1e-12)).mean()),
                   'mean_shift': float((state['z'].mean(-1)-ref['z'].mean(-1)).mean())})
        merger.append({'flips':flips,'units':pre.numel(),'fraction':flips/pre.numel()})
    pre = trace['decoder_pre']
    flips = int(((pre>0)!=(anchor['decoder_pre']>0)).sum())
    return {'ln':ln,'merger':merger,'decoder':{'flips':flips,'units':pre.numel(),'fraction':flips/pre.numel()}}


def native_score(frozen, probe, windows, baseline, event, inputs, projected_reference, anchor, channel_bits, bits):
    layer = frozen.model.attn_model_list[-1]
    counts = {'ln':0,'merger':0,'decoder':0}

    def ln_hook(_module,args,output):
        index=counts['ln'];counts['ln']+=1
        if bits & 1:
            ref=anchor['sides'][index]
            return ref['norm']+(args[0]-ref['z'])*ref['scale']
        return None

    def merger_hook(_module,args,_output):
        index=counts['merger'];counts['merger']+=1
        return args[0]*anchor['sides'][index]['merger_gate'] if bits & 2 else None

    def decoder_hook(_module,args,_output):
        counts['decoder']+=1
        return args[0]*anchor['decoder_gate'] if bits & 4 else None

    handles=[layer.multi_head_target.layer_norm.register_forward_hook(ln_hook),
             layer.merger.act.register_forward_hook(merger_hook),
             frozen.model.affinity_score.act.register_forward_hook(decoder_hook)]
    try:
        value=channels.native_score(frozen,probe,windows,baseline,event,inputs,projected_reference,channel_bits)
    finally:
        for handle in handles:handle.remove()
    if counts!={'ln':2,'merger':2,'decoder':1}:
        raise RuntimeError(f'Nonlinearity native hook counts {counts}')
    return value


def evaluate_case(frozen, planned, prior):
    probe=_probe(planned['probe'])
    result={'target_event_id':probe.target.event_id,'contexts':{}}
    errors=dict.fromkeys(('unmasked_identity','reference_identity','prior_replay','full_native',
                          'native_clamps','affine_projection','affine_interaction','boundary_additivity'),0.)
    for context,windows in zip(('old','new'),planned['windows']):
        baseline=capture_gate(frozen,probe,windows,probe.crossing_outside_time)
        base_projected=channels.project(frozen,exact.route_inputs(frozen,baseline))
        base_states=boundary(frozen,base_projected,base_projected,7)
        base_anchor=make_anchor(frozen,base_states)
        for bits in range(8):
            value=readout(frozen,base_states,base_anchor,bits)[0]
            errors['unmasked_identity']=max(errors['unmasked_identity'],abs(float(value)-baseline['logit']))
        deltas=local_changes(frozen,baseline,planned['panel'])
        rows={}
        for event in planned['panel']:
            key=str(event)
            ref_inputs=exact.route_inputs(frozen,baseline,event)
            ref_projected=channels.project(frozen,ref_inputs)
            ref_states=boundary(frozen,ref_projected,ref_projected,7)
            anchor=make_anchor(frozen,ref_states)
            d0=baseline['logit']-anchor['logit']
            coeffs=coefficients(frozen,ref_states,anchor)
            for bits in range(8):
                errors['reference_identity']=max(errors['reference_identity'],abs(float(readout(frozen,ref_states,anchor,bits)[0])-anchor['logit']))
            paths=exact.physical_paths(baseline,event,deltas[event])
            focal=planned['events'][key]['focal_name']
            eligible=len(paths)>=2 and any(p['name']==focal for p in paths)
            partials={'p':exact.packet_partition(deltas[event],paths,focal),
                      'c':exact.packet_partition(deltas[event],paths,focal,True),'a':deltas[event]}
            inputs={k:exact.route_inputs(frozen,baseline,event,v) for k,v in partials.items()}
            projected={k:channels.project(frozen,v) for k,v in inputs.items()}
            mode_rows={}
            native_full=capture_gate(frozen,probe,windows,probe.crossing_outside_time,event)['logit']
            for mode,channel_bits in MODES.items():
                states={k:boundary(frozen,ref_projected,v,channel_bits) for k,v in projected.items()}
                effects={str(bits):{} for bits in range(8)}
                monitor={}
                for subset,values in states.items():
                    for bits in range(8):
                        value,trace=readout(frozen,values,anchor,bits)
                        logit=float(value)
                        effects[str(bits)][subset]=baseline['logit']-logit
                        if bits==0:monitor[subset]=monitors(values,anchor,trace)
                        if event in planned['diagnostic_ids']:
                            native=native_score(frozen,probe,windows,baseline,event,inputs[subset],ref_projected,anchor,channel_bits,bits)
                            errors['native_clamps']=max(errors['native_clamps'],abs(native-logit))
                cells={bits:exact.cancellation_record(d0,e['p'],e['c'],e['a'],eligible) for bits,e in effects.items()}
                old=prior['contexts'][context][key]['cells'][str(channel_bits)]
                for name in ('d0','dp','dc','da','ep','ec','ea','interaction'):
                    errors['prior_replay']=max(errors['prior_replay'],abs(old[name]-cells['0'][name]))
                if old['qualified']!=cells['0']['qualified']:
                    raise RuntimeError('Native-downstream label does not reproduce archived channel results')
                if mode=='dynamic_attention':
                    errors['full_native']=max(errors['full_native'],abs(baseline['logit']-native_full-cells['0']['da']))
                affine={subset:projection(coeffs,ref_states,value) for subset,value in states.items()}
                errors['affine_projection']=max(errors['affine_projection'],*(abs(cells['7']['e'+k]-v) for k,v in affine.items()))
                # The full readout is affine in these coordinates in BOTH modes.
                # Only fixed attention also makes the physical p/c boundary shifts additive.
                if mode=='fixed_attention':
                    errors['affine_interaction']=max(errors['affine_interaction'],abs(cells['7']['interaction']))
                    for side in range(2):
                        for name in ('z','root'):
                            diff=states['a'][side][name]-states['p'][side][name]-states['c'][side][name]+ref_states[side][name]
                            errors['boundary_additivity']=max(errors['boundary_additivity'],float(diff.abs().max()))
                dp=[a[n]-b[n] for a,b in zip(ref_states,states['p']) for n in ('z','root')]
                dc=[a[n]-b[n] for a,b in zip(ref_states,states['c']) for n in ('z','root')]
                pvec,cvec=torch.cat([v.flatten() for v in dp]),torch.cat([v.flatten() for v in dc])
                denom=float(pvec.norm()*cvec.norm())
                mode_rows[mode]={'cells':cells,'native_monitors':monitor,'affine_projected_effects':affine,
                    'coefficient_norm':float(torch.sqrt(sum(g.square().sum() for g in coeffs))),
                    'boundary_cosine':float((pvec*cvec).sum())/denom if denom>1e-12 else None,
                    'freeze_factorial_ea':channels.factorial({b:c['ea'] for b,c in cells.items()})}
            rows[key]={'eligible':eligible,'focal_name':focal,'path_count':len(paths),'modes':mode_rows}
        result['contexts'][context]=rows
    for name,value in errors.items():
        if value>(1e-6 if name=='unmasked_identity' else 1e-5):
            raise RuntimeError(f'Nonlinearity validation {name}={value}')
    result['maximum_errors']=errors
    return result


def source_hashes(dataset):
    config=load_config(ROOT/f'configs/{dataset}_full_panel.yaml')
    files=[*sorted((ROOT/'src/sampling_cliff').glob('*.py')),*sorted((ROOT/'tests').glob('*.py')),
           *sorted((ROOT/'vendor').rglob('*.py')),PROTOCOL,RUN/'command.sh',RUN/'idea_card.md',RUN/'variant_spec.json',
           ROOT/f'configs/{dataset}_full_panel.yaml',RESULTS/f'{dataset}_cancellation_channels_plans.json',
           *[RESULTS/f'{dataset}_cancellation_channels_{s}_outcomes.json' for s in ('development','replication')],
           BASE/'runs/tgat_cancellation_channels/run_summary.json']
    files += [ROOT/config['paths'][k] for k in ('events','node_features','edge_features','checkpoint')]
    return {str(p.relative_to(ROOT)):sha256_file(p) for p in dict.fromkeys(files)}


def lock():
    if LOCK.exists():raise RuntimeError('Never overwrite nonlinearity lock')
    result={'created_at':datetime.now(timezone.utc).isoformat(),'protocol_sha256':sha256_file(PROTOCOL),
            'git_head':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),'datasets':{}}
    for dataset in ('wikipedia','reddit'):
        hashes=source_hashes(dataset)
        plans=json.loads((RESULTS/f'{dataset}_cancellation_channels_plans.json').read_text())
        if len(plans['development'])!=100 or len(plans['replication'])!=100:raise RuntimeError('Missing fixed cases')
        result['datasets'][dataset]={'provenance':hashes,'case_count':200}
        with tarfile.open(RESULTS/f'{dataset}_cancellation_nonlinearity_sources.tar.gz','w:gz') as archive:
            for relative in hashes:
                p=ROOT/relative
                if p.suffix not in ('.npy','.csv','.pth'):archive.add(p,arcname=relative)
    _save(LOCK,result)


def read_plans(dataset,split):
    locked=json.loads(LOCK.read_text())
    if sha256_file(PROTOCOL)!=locked['protocol_sha256']:raise RuntimeError('Protocol changed')
    for relative,digest in locked['datasets'][dataset]['provenance'].items():
        if sha256_file(ROOT/relative)!=digest:raise RuntimeError(f'Locked source/asset changed: {relative}')
    source=json.loads((RESULTS/f'{dataset}_cancellation_channels_plans.json').read_text())
    prior=json.loads((RESULTS/f'{dataset}_cancellation_channels_{split}_outcomes.json').read_text())
    return source[split],prior['cases']


def evaluate(dataset,split,smoke=False):
    plans,prior=read_plans(dataset,split)
    _,_,frozen=_load(dataset)
    output=RESULTS/f'{dataset}_cancellation_nonlinearity_{split}_{"smoke2" if smoke else "outcomes"}.json'
    if output.exists():raise RuntimeError('Never overwrite nonlinearity outcomes')
    result={'dataset':dataset,'split':split,'lock_sha256':sha256_file(LOCK),'cases':[]}
    start=time.monotonic()
    for index,plan in enumerate(plans[:2] if smoke else plans):
        if prior[index]['target_event_id']!=plan['probe']['target']['event_id']:raise RuntimeError('Case alignment')
        result['cases'].append(evaluate_case(frozen,plan,prior[index]))
        if (index+1)%10==0:
            print(json.dumps({'stage':'nonlinearity','dataset':dataset,'split':split,'completed':index+1,'seconds':time.monotonic()-start}),flush=True)
            _save(str(output)+'.progress.json',result)
    result['elapsed_seconds']=time.monotonic()-start
    _save(output,result)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=('lock','evaluate'))
    parser.add_argument('--dataset',choices=('wikipedia','reddit'))
    parser.add_argument('--split',choices=('development','replication'))
    parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args()
    if args.stage=='lock':lock()
    else:evaluate(args.dataset,args.split,args.smoke)

if __name__=='__main__':main()

"""Feasibility-gated, count-preserving real-event sampler overrides on reuse balance."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import heapq
import itertools
import json
import subprocess
import tarfile
import time

import numpy as np
import torch

from . import exact_cancellation as exact
from . import cancellation_channels as channels
from . import cancellation_nonlinearity as nonlinear
from . import cancellation_geometry as geometry
from .data import load_config
from .gate_clock import GateClockFinder, capture_gate
from .history_prediction import _load, _probe
from .model import sha256_file
from .path_direction import local_changes, top_score
from .tgat_why import _save

ROOT, BASE, RESULTS = exact.ROOT, exact.BASE, exact.RESULTS
RUN = BASE / 'runs/tgat_balance_intervention'
PROTOCOL = BASE / 'PREREG_TGAT_BALANCE_INTERVENTION.md'
LOCK = RESULTS / 'tgat_balance_intervention_lock.json'
DESCRIPTORS = ('focal_local_change', 'complement_local_change', 'root_gap', 'key_gap', 'value_gap')
CALIPER = .02


def score(counts):
    return 2 * min(counts) / sum(counts) if sum(counts) else 0.


def pair_key(pair):
    return (sum(x['rank'] for x in pair), *(v for x in pair for v in (x['out'], x['in'])))


def candidate_pairs(options, counts):
    groups = [{d: [o for o in side if o['change'] == d] for d in (-1, 0, 1)} for side in options]
    products = []
    original = score(counts)
    for change in (-1, 1):
        altered = [counts[0] + change, counts[1] - change]
        value = score(altered)
        if min(altered) >= 0 and (original >= .5) != (value >= .5) and abs(value - original) >= .25:
            products.append(itertools.product(groups[0][change], groups[1][-change]))
    controls = list(itertools.product(groups[0][0], groups[1][0]))
    # The bounded search is ranked structurally before any local model descriptors.
    treatment_count = sum(len(groups[0][d]) * len(groups[1][-d]) for d in (-1, 1)
        if min(counts[0]+d, counts[1]-d) >= 0
        and (original >= .5) != (score([counts[0]+d, counts[1]-d]) >= .5)
        and abs(score([counts[0]+d, counts[1]-d])-original) >= .25)
    treatment = heapq.nsmallest(32, itertools.chain.from_iterable(products), key=pair_key)
    return treatment, heapq.nsmallest(32, controls, key=pair_key), treatment_count, len(controls)


def rel_error(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return np.abs(a-b) / np.maximum(np.maximum(np.abs(a), np.abs(b)), 1e-12)


def choose_pair(treatments, controls):
    if not treatments or not controls:
        return None, None
    t = np.asarray([r['descriptors'] for r in treatments])
    c = np.asarray([r['descriptors'] for r in controls])
    errors = rel_error(t[:, None, :], c[None, :, :])
    maximum, total = errors.max(2), errors.sum(2)
    candidates = np.argwhere(maximum <= CALIPER)
    minimum = float(maximum.min())
    if not len(candidates):
        return None, minimum
    i, j = min(candidates, key=lambda ij: (maximum[tuple(ij)], total[tuple(ij)],
                                         pair_key(treatments[ij[0]]['swaps']),
                                         pair_key(controls[ij[1]]['swaps'])))
    return {'treatment_index': int(i), 'control_index': int(j),
            'relative_errors': errors[i, j].tolist()}, minimum


def pools(frozen, probe, windows):
    finder = GateClockFinder(frozen.neighbor_finder, probe, windows, probe.crossing_outside_time)
    result = []
    for side, node in enumerate((probe.target.source, probe.target.destination)):
        nodes, ids, times = finder.find_before(node, probe.target.timestamp)
        rows = [(int(e), int(n), float(np.float32(t))) for n, e, t in zip(nodes, ids, times)
                if int(e) not in set(windows[side])]
        rows = rows[-20:][::-1]
        histories = finder.get_temporal_neighbor([r[1] for r in rows], [r[2] for r in rows], frozen.num_neighbors)[1] if rows else []
        result.append([{'id': e, 'node': n, 'time': t, 'rank': rank+1,
                        'lower_ids': [int(x) for x in history if x]}
                       for rank, ((e, n, t), history) in enumerate(zip(rows, histories))])
    return result


def options_for(planned, event, incoming, baseline):
    focal = planned['events'][str(event)]['focal_name']
    result = []
    protected = {event, planned['probe']['retimed_event_id'], planned['probe']['displaced_event_id']}
    for side in (0, 1):
        options = []
        for slot, outgoing in enumerate(baseline['root_ids'][side]):
            outgoing = int(outgoing)
            if not outgoing or outgoing in protected or focal == f'{side}/event:{outgoing}':
                continue
            contains = event in baseline['lower'][side*2+1]['ids'][slot]
            for row in incoming[side]:
                if row['id'] in protected:
                    continue
                options.append({'side': side, 'out': outgoing, 'in': row['id'], 'rank': row['rank'],
                                'change': int(event in row['lower_ids']) - int(contains)})
        result.append(options)
    return result


def changed_windows(probe, old, swaps, frozen):
    finder = GateClockFinder(frozen.neighbor_finder, probe, old, probe.crossing_outside_time)
    windows = [list(w) for w in old]
    for swap in swaps:
        side = swap['side']
        ids = [e for e in windows[side] if e and e != swap['out']] + [swap['in']]
        if len(ids) != sum(bool(e) for e in old[side]) or len(ids) != len(set(ids)):
            raise RuntimeError('Swap changed root count or duplicated a root event')
        node = (probe.target.source, probe.target.destination)[side]
        _, order, _ = finder.find_before(node, probe.target.timestamp)
        positions = {int(e): j for j, e in enumerate(order)}
        if not set(ids) <= set(positions):
            raise RuntimeError('Swap includes invisible or nonincident root event')
        ids.sort(key=positions.__getitem__)
        windows[side] = ids + [0] * (frozen.num_neighbors-len(ids))
    return windows


def side_summary(frozen, old, state, side, swap, planned):
    """Endpoint-local descriptors; no full masked-query evaluation or gradients."""
    changes = local_changes(frozen, state, planned['panel'])
    alt_slot = {int(e): i for i, e in enumerate(state['root_ids'][side]) if e}
    order = [alt_slot[int(e) if swap is None or int(e) != swap['out'] else swap['in']]
             if e else i for i, e in enumerate(old['root_ids'][side])]
    before, after = old['top'][side], state['top'][side]
    mh = frozen.model.attn_model_list[-1].multi_head_target
    token0 = torch.cat([before['seq'], before['seq_e'], before['seq_t']], -1)
    token1 = torch.cat([after['seq'][:, order], after['seq_e'][:, order], after['seq_t'][:, order]], -1)
    gap = (token1-token0).double()
    with torch.no_grad():
        key = gap @ mh.w_ks.weight.detach().cpu().double().T
        value = gap @ mh.w_vs.weight.detach().cpu().double().T
    result = {'root_gap2': float(((after['src']-before['src']).double()**2).sum()),
              'key_gap2': float((key**2).sum()), 'value_gap2': float((value**2).sum()), 'events': {}}
    for event in planned['panel']:
        focal = planned['events'][str(event)]['focal_name']
        paths = [p for p in exact.physical_paths(state, event, changes[event]) if p['group']//2 == side]
        p2 = c2 = 0.
        for path in paths:
            norm2 = float((changes[event][path['group']][path['row']].double()**2).sum())
            if path['name'] == focal:
                p2 += norm2
            else:
                c2 += norm2
        result['events'][str(event)] = {'count': len(paths), 'focal2': p2, 'complement2': c2,
                                      'names': [p['name'] for p in paths]}
    return result


def assemble(parts, event, swaps):
    rows = [p['events'][str(event)] for p in parts]
    values = [sum(r['focal2'] for r in rows), sum(r['complement2'] for r in rows),
              *[sum(p[k] for p in parts) for k in ('root_gap2', 'key_gap2', 'value_gap2')]]
    counts = [r['count'] for r in rows]
    return {'swaps': list(swaps), 'descriptors': np.sqrt(values).tolist(),
            'counts': counts, 'score': score(counts)}


def prepare_case(frozen, planned):
    probe = _probe(planned['probe'])
    windows = planned['windows'][0]
    old = capture_gate(frozen, probe, windows, probe.crossing_outside_time)
    incoming = pools(frozen, probe, windows)
    cache = {}
    baseline_parts = [side_summary(frozen, old, old, side, None, planned) for side in (0, 1)]
    row = {'probe': planned['probe'], 'windows': windows, 'panel': planned['panel'], 'pools': incoming,
           'events': {}, 'selected': None, 'side_summaries': cache, 'baseline_parts': baseline_parts}
    def descriptor(event, pair):
        parts = []
        for swap in pair:
            key = f"{swap['side']}/{swap['out']}/{swap['in']}"
            if key not in cache:
                one = changed_windows(probe, windows, [swap], frozen)
                state = capture_gate(frozen, probe, one, probe.crossing_outside_time)
                cache[key] = side_summary(frozen, old, state, swap['side'], swap, planned)
            parts.append(cache[key])
        return assemble(parts, event, pair)
    structures = {}
    for event in sorted(planned['panel']):
        prior = planned['events'][str(event)]
        if not prior['eligible']:
            continue
        counts = [p['events'][str(event)]['count'] for p in baseline_parts]
        original = assemble(baseline_parts, event, [])
        t, c, nt, nc = candidate_pairs(options_for(planned, event, incoming, old), counts)
        structures[event] = (t, c)
        row['events'][str(event)] = {'focal_name': prior['focal_name'], 'baseline': original,
                                    'structural_treatments': nt, 'structural_controls': nc,
                                    'treatments': [], 'controls': [], 'match': None,
                                    'minimum_maximum_relative_error': None}
    for event, (ts, cs) in structures.items():
        detail = row['events'][str(event)]
        if row['selected'] is not None or not ts or not cs:
            continue
        detail['treatments'] = [descriptor(event, pair) for pair in ts]
        detail['controls'] = [descriptor(event, pair) for pair in cs]
        # Check descriptor composition against the structure-only count prediction.
        for kind in ('treatments', 'controls'):
            for d in detail[kind]:
                counts = [detail['baseline']['counts'][s] + d['swaps'][s]['change'] for s in (0, 1)]
                if d['counts'] != counts:
                    raise RuntimeError('Native composed counts differ from structural prediction')
        matched, minimum = choose_pair(detail['treatments'], detail['controls'])
        detail['minimum_maximum_relative_error'] = minimum
        detail['match'] = matched
        if matched is not None:
            row['selected'] = {'event': event, 'focal_name': detail['focal_name'],
                'treatment': detail['treatments'][matched['treatment_index']],
                'control': detail['controls'][matched['control_index']], 'relative_errors': matched['relative_errors']}
    # Verify every selected combination through actual JOINT native sampling.
    if row['selected'] is not None:
        sel = row['selected']
        errors = []
        for arm in ('treatment', 'control'):
            joint_windows = changed_windows(probe, windows, sel[arm]['swaps'], frozen)
            state = capture_gate(frozen, probe, joint_windows, probe.crossing_outside_time)
            parts = [side_summary(frozen, old, state, side, sel[arm]['swaps'][side], planned) for side in (0, 1)]
            actual = assemble(parts, sel['event'], sel[arm]['swaps'])
            error = float(np.max(np.abs(np.asarray(actual['descriptors'])-sel[arm]['descriptors'])))
            errors.append(error)
            if error > 1e-5 or actual['counts'] != sel[arm]['counts']:
                raise RuntimeError('Endpoint descriptor assembly differs from native joint sampling')
            if sel['focal_name'] not in sum((p['events'][str(sel['event'])]['names'] for p in parts), []):
                raise RuntimeError('Joint sampler lost semantic focal path')
            sel[arm]['windows'] = joint_windows
        row['joint_descriptor_error'] = max(errors)
    return row


def provenance(dataset):
    config = load_config(ROOT / f'configs/{dataset}_full_panel.yaml')
    inputs = [RESULTS/f'{dataset}_cancellation_balance_features.json',
              BASE/'runs/tgat_cancellation_balance/run_summary.json']
    files = [*sorted((ROOT/'src/sampling_cliff').glob('*.py')), *sorted((ROOT/'tests').glob('*.py')),
             *sorted((ROOT/'vendor').rglob('*.py')), PROTOCOL, RUN/'idea_card.md', RUN/'variant_spec.json',
             RUN/'command.sh', RUN/'audit.py', ROOT/f'configs/{dataset}_full_panel.yaml', *inputs]
    files += [ROOT/config['paths'][k] for k in ('events','node_features','edge_features','checkpoint')]
    return {str(p.relative_to(ROOT)): sha256_file(p) for p in files}


def prepare(dataset):
    output = RESULTS/f'{dataset}_balance_intervention_plans.json'
    if output.exists():
        raise RuntimeError('Never overwrite balance intervention plans')
    plans = json.loads((RESULTS/f'{dataset}_cancellation_balance_features.json').read_text())['cases']
    _, _, frozen = _load(dataset)
    result = {'dataset': dataset, 'cases': [], 'started_at': datetime.now(timezone.utc).isoformat()}
    started = time.monotonic()
    for index, plan in enumerate(plans):
        result['cases'].append(prepare_case(frozen, plan))
        if (index+1) % 10 == 0:
            print(json.dumps({'stage':'balance_intervention_prepare','dataset':dataset,'completed':index+1,
                'matched_queries':sum(c['selected'] is not None for c in result['cases']),
                'seconds':time.monotonic()-started}), flush=True)
            _save(str(output)+'.progress.json', result)
    result['provenance'] = provenance(dataset)
    result['elapsed_seconds'] = time.monotonic()-started
    _save(output, result)
    with tarfile.open(str(output)+'.sources.tar.gz','w:gz') as archive:
        for relative in result['provenance']:
            p=ROOT/relative
            if p.suffix not in ('.csv','.npy','.pth'):
                archive.add(p,arcname=relative)


def read_plan(dataset):
    p=RESULTS/f'{dataset}_balance_intervention_plans.json'
    source=json.loads(p.read_text())
    for relative,digest in source['provenance'].items():
        if sha256_file(ROOT/relative)!=digest:
            raise RuntimeError(f'Intervention source/input changed: {relative}')
    return source


def lock():
    if LOCK.exists():
        raise RuntimeError('Never overwrite intervention lock')
    result={'created_at':datetime.now(timezone.utc).isoformat(),'protocol_sha256':sha256_file(PROTOCOL),
            'datasets':{},'git_head':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()}
    for dataset in ('wikipedia','reddit'):
        source=read_plan(dataset)
        if len(source['cases'])!=100:
            raise RuntimeError('Incomplete feasibility cohort')
        matched=sum(c['selected'] is not None for c in source['cases'])
        structural=sum(any(e['structural_treatments'] and e['structural_controls'] for e in c['events'].values()) for c in source['cases'])
        result['datasets'][dataset]={'plans_sha256':sha256_file(RESULTS/f'{dataset}_balance_intervention_plans.json'),
                                    'matched_queries':matched,'structurally_eligible_queries':structural,
                                    'feasibility_gate':matched>=30}
    result['proceed_to_outcomes']=all(d['feasibility_gate'] for d in result['datasets'].values())
    _save(LOCK,result)
    print(json.dumps(result,indent=2))


def measure(frozen,probe,windows,event,focal_name):
    baseline=capture_gate(frozen,probe,windows,probe.crossing_outside_time)
    delta=local_changes(frozen,baseline,[event])[event]
    paths=exact.physical_paths(baseline,event,delta)
    effects={str(bits):baseline['logit']-exact.route_score(frozen,baseline,event,delta,bits) for bits in range(8)}
    p=exact.packet_partition(delta,paths,focal_name)
    c=exact.packet_partition(delta,paths,focal_name,True)
    dp=baseline['logit']-exact.route_score(frozen,baseline,event,p)
    dc=baseline['logit']-exact.route_score(frozen,baseline,event,c)
    qualified=exact.cancellation_record(effects['0'],dp,dc,effects['7'],len(paths)>=2 and any(x['name']==focal_name for x in paths))
    native=capture_gate(frozen,probe,windows,probe.crossing_outside_time,event)
    errors={'full_native':abs(baseline['logit']-native['logit']-effects['7']),
            'frozen':abs(baseline['logit']-top_score(frozen,baseline,event)[0]-effects['0']),
            'unmasked':abs(exact.route_score(frozen,baseline)-baseline['logit'])}
    for partial,expected in ((None,effects['0']),(delta,effects['7']),(p,dp),(c,dc)):
        inputs=exact.route_inputs(frozen,baseline,event,partial)
        value=exact.native_clamped_score(frozen,probe,windows,probe.crossing_outside_time,baseline,event,inputs)
        errors['clamp']=max(errors.get('clamp',0.),abs(baseline['logit']-value-expected))
    ref=channels.project(frozen,exact.route_inputs(frozen,baseline,event))
    boundary=nonlinear.boundary(frozen,ref,ref,6)
    anchor=nonlinear.make_anchor(frozen,boundary)
    coefficients=nonlinear.coefficients(frozen,boundary,anchor)
    weights=geometry.effective_weights(frozen,ref,coefficients,paths,baseline['top'][0]['src'].shape[-1])
    deltas=np.array([delta[p['group']][p['row']].double().numpy() for p in paths])
    terms=np.einsum('ij,ij->i',weights,deltas)
    endpoint=[float(sum(v for p,v in zip(paths,terms) if p['group']//2==s)) for s in (0,1)]
    budget=sum(map(abs,endpoint))
    affine={'endpoint_effects':endpoint,'opposed_meaningful':endpoint[0]*endpoint[1]<0 and min(map(abs,endpoint))>=.01,
            'normalized_cancellation':(budget-abs(sum(endpoint)))/budget if budget else 0.,
            'paths':paths,'weights':weights.tolist(),'deltas':deltas.tolist(),'packet_effects':terms.tolist()}
    for name,value in errors.items():
        if value>(1e-6 if name=='unmasked' else 1e-5):
            raise RuntimeError(f'Intervention identity failed: {name}={value}')
    return {'baseline_logit':baseline['logit'],'projection_effects':effects,'physical':qualified,'affine':affine,'errors':errors}


def evaluate(dataset,smoke=False):
    locked=json.loads(LOCK.read_text())
    if not locked['proceed_to_outcomes']:
        raise RuntimeError('Feasibility failed; no new masked-query/path outcomes authorized by protocol')
    source=read_plan(dataset)
    if sha256_file(PROTOCOL)!=locked['protocol_sha256'] or sha256_file(RESULTS/f'{dataset}_balance_intervention_plans.json')!=locked['datasets'][dataset]['plans_sha256']:
        raise RuntimeError('Locked intervention changed')
    output=RESULTS/f'{dataset}_balance_intervention_{"smoke2" if smoke else "outcomes"}.json'
    if output.exists():
        raise RuntimeError('Never overwrite intervention outcomes')
    _,_,frozen=_load(dataset)
    chosen=[c for c in source['cases'] if c['selected'] is not None]
    result={'dataset':dataset,'lock_sha256':sha256_file(LOCK),'started_at':datetime.now(timezone.utc).isoformat(),'cases':[]}
    for case in chosen[:2] if smoke else chosen:
        sel=case['selected'];probe=_probe(case['probe'])
        row={'target_event_id':probe.target.event_id,'event':sel['event'], 'contexts':{}}
        for arm,windows in [('old',case['windows']),('treatment',sel['treatment']['windows']),('control',sel['control']['windows'])]:
            row['contexts'][arm]=measure(frozen,probe,windows,sel['event'],sel['focal_name'])
        result['cases'].append(row)
    _save(output,result)


def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=('prepare','lock','evaluate'))
    p.add_argument('--dataset',choices=('wikipedia','reddit'));p.add_argument('--smoke',action='store_true')
    a=p.parse_args()
    if a.stage=='prepare':prepare(a.dataset)
    elif a.stage=='lock':lock()
    else:evaluate(a.dataset,a.smoke)


if __name__=='__main__':main()

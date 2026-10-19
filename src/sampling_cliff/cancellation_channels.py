"""Exact top attention/content/root factorial interventions on physical paths."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import subprocess
import tarfile
import time

import numpy as np
import torch

from . import exact_cancellation as exact
from .cancellation_prediction import previous_contexts
from .data import load_config
from .gate_clock import GateClockFinder, capture_gate, plan_gate_case
from .history_prediction import _load, _probe
from .model import sha256_file
from .path_direction import BASE, ROOT, local_changes
from .selection import select_boundary_probes
from .tgat_why import _save

RESULTS = BASE / 'results'
RUN = BASE / 'runs/tgat_cancellation_channels'
PROTOCOL = BASE / 'PREREG_TGAT_CANCELLATION_CHANNELS.md'
LOCK = RESULTS / 'tgat_cancellation_channels_lock.json'
ARMS = {'full': 7, 'fixed_attention': 6, 'attention_only': 1,
        'value_only': 2, 'root_only': 4, 'attention_value': 3,
        'attention_root': 5, 'direct_only': 0}


def project(frozen, inputs):
    """Keep attention, projected content, and root bypass in separate tensors."""
    layer = frozen.model.attn_model_list[-1]
    mh = layer.multi_head_target
    states = []
    with torch.no_grad():
        for state in inputs:
            root = state['src']
            query = torch.cat([root.unsqueeze(1), torch.zeros_like(root.unsqueeze(1)), state['src_t']], -1)
            key = torch.cat([state['key'], state['edge'], state['lag']], -1)
            value = torch.cat([state['value'], state['edge'], state['lag']], -1)
            def heads(tensor, width):
                batch, length = tensor.shape[:2]
                return tensor.view(batch, length, mh.n_head, width).permute(2, 0, 1, 3).contiguous().view(-1, length, width)
            q, k, v = heads(mh.w_qs(query), mh.d_k), heads(mh.w_ks(key), mh.d_k), heads(mh.w_vs(value), mh.d_v)
            alpha = mh.attention(q, k, v, mask=state['mask'].unsqueeze(1).repeat(mh.n_head, 1, 1))[1]
            states.append({'alpha': alpha, 'value': v, 'query': query, 'root': root})
    return states


def channel_score(frozen, reference, changed, bits):
    layer = frozen.model.attn_model_list[-1]
    mh = layer.multi_head_target
    embeddings = []
    with torch.no_grad():
        for ref, alt in zip(reference, changed):
            alpha = alt['alpha'] if bits & 1 else ref['alpha']
            value = alt['value'] if bits & 2 else ref['value']
            residual = alt['query'] if bits & 4 else ref['query']
            root = alt['root'] if bits & 4 else ref['root']
            batch, length = residual.shape[:2]
            output = torch.bmm(alpha, value).view(mh.n_head, batch, length, mh.d_v)
            output = output.permute(1, 2, 0, 3).contiguous().view(batch, length, -1)
            output = mh.layer_norm(mh.dropout(mh.fc(output)) + residual)
            embeddings.append(layer.merger(output.squeeze(1), root))
        return float(frozen.model.affinity_score(*embeddings).reshape(-1)[0])


def native_score(frozen, probe, windows, baseline, event, inputs, reference, bits):
    """Independent native forward with hooks at actual channel boundaries."""
    model = frozen.model
    layer = model.attn_model_list[-1]
    mh = layer.multi_head_target
    count = {'top': 0, 'value': 0, 'alpha': 0, 'fc': 0, 'residual': 0, 'merger': 0}
    projected = {}

    def top_pre(_module, _args):
        side = count['top']; count['top'] += 1
        s = inputs[side]
        return s['src'], s['src_t'], s['key'], s['lag'], s['edge'], s['mask']

    def value_pre(_module, _args):
        side = count['value']; count['value'] += 1
        s = inputs[side]
        return (torch.cat([s['value'], s['edge'], s['lag']], -1),)

    def scaled_post(_module, args, output):
        side = count['alpha']; count['alpha'] += 1
        alpha = output[1] if bits & 1 else reference[side]['alpha']
        value = args[2] if bits & 2 else reference[side]['value']
        return torch.bmm(alpha, value), alpha

    def fc_post(_module, _args, output):
        side = count['fc']; count['fc'] += 1
        projected[side] = mh.dropout(output)

    def residual_pre(_module, args):
        side = count['residual']; count['residual'] += 1
        if not bits & 4:
            return (projected[side] + reference[side]['query'],)
        return None

    def merger_pre(_module, args):
        side = count['merger']; count['merger'] += 1
        return args[0], args[1] if bits & 4 else reference[side]['root']

    handles = [layer.register_forward_pre_hook(top_pre), mh.w_vs.register_forward_pre_hook(value_pre),
               mh.attention.register_forward_hook(scaled_post), mh.fc.register_forward_hook(fc_post),
               mh.layer_norm.register_forward_pre_hook(residual_pre), layer.merger.register_forward_pre_hook(merger_pre)]
    finder = GateClockFinder(frozen.neighbor_finder, probe, windows, probe.crossing_outside_time, event)
    original = model.ngh_finder
    try:
        model.ngh_finder = finder
        with torch.no_grad():
            result = model.get_prob(np.asarray([probe.target.source]), np.asarray([probe.target.destination]),
                                    np.asarray([probe.target.timestamp]), logit=True)
    finally:
        model.ngh_finder = original
        for handle in handles:
            handle.remove()
    if any(value != 2 for value in count.values()):
        raise RuntimeError(f'Native channel hook counts: {count}')
    return float(result[0])


def factorial(values):
    result = {}
    for bits in range(1, 8):
        result[str(bits)] = sum((-1)**(bits.bit_count()-subset.bit_count()) * values[str(subset)]
                                for subset in range(8) if subset & bits == subset)
    return result


def evaluate_case(frozen, planned, prior=None):
    probe = _probe(planned['probe'])
    errors = dict.fromkeys(('unmasked_identity', 'zero_direct', 'full_native', 'prior_full', 'native_channels'), 0.)
    result = {'target_event_id': probe.target.event_id, 'contexts': {}}
    for context, windows in zip(('old', 'new'), planned['windows']):
        baseline = capture_gate(frozen, probe, windows, probe.crossing_outside_time)
        base_inputs = exact.route_inputs(frozen, baseline)
        base_projected = project(frozen, base_inputs)
        for bits in range(8):
            errors['unmasked_identity'] = max(errors['unmasked_identity'], abs(channel_score(frozen, base_projected, base_projected, bits)-baseline['logit']))
        deltas = local_changes(frozen, baseline, planned['panel'])
        rows = {}
        for event in planned['panel']:
            key = str(event)
            direct_inputs = exact.route_inputs(frozen, baseline, event)
            reference = project(frozen, direct_inputs)
            direct_logit = exact.score_inputs(frozen, direct_inputs)
            d0 = baseline['logit'] - direct_logit
            paths = exact.physical_paths(baseline, event, deltas[event])
            focal = planned['events'][key]['focal_name']
            selected = exact.packet_partition(deltas[event], paths, focal)
            complement = exact.packet_partition(deltas[event], paths, focal, True)
            eligible = len(paths) >= 2 and any(path['name'] == focal for path in paths)
            all_inputs = {}
            effects = {str(bits): {} for bits in range(8)}
            for subset, delta in (('p', selected), ('c', complement), ('a', deltas[event])):
                inputs = exact.route_inputs(frozen, baseline, event, delta)
                all_inputs[subset] = inputs
                changed = project(frozen, inputs)
                for bits in range(8):
                    logit = channel_score(frozen, reference, changed, bits)
                    effects[str(bits)][subset] = baseline['logit'] - logit
                    if bits == 0:
                        errors['zero_direct'] = max(errors['zero_direct'], abs(logit-direct_logit))
                    if event in planned['diagnostic_ids']:
                        native = native_score(frozen, probe, windows, baseline, event, inputs, reference, bits)
                        errors['native_channels'] = max(errors['native_channels'], abs(native-logit))
            native_full = capture_gate(frozen, probe, windows, probe.crossing_outside_time, event)['logit']
            errors['full_native'] = max(errors['full_native'], abs(baseline['logit']-native_full-effects['7']['a']))
            cells = {bits: exact.cancellation_record(d0, e['p'], e['c'], e['a'], eligible)
                     for bits, e in effects.items()}
            if prior is not None:
                old = prior['contexts'][context][key]['physical']
                for name in ('d0','dp','dc','da','ep','ec','ea','interaction'):
                    errors['prior_full'] = max(errors['prior_full'], abs(old[name]-cells['7'][name]))
                if old['qualified'] != cells['7']['qualified']:
                    raise RuntimeError('Full cancellation label differs from archived exact experiment')
            rows[key] = {'eligible': eligible, 'path_count': len(paths), 'focal_name': focal,
                         'focal_is_root': any(p['name']==focal and p['group']%2==0 for p in paths),
                         'root_paths': sum(p['group']%2==0 for p in paths),
                         'neighbor_paths': sum(p['group']%2==1 for p in paths),
                         'cells': cells, 'factorial_ea': factorial({b:c['ea'] for b,c in cells.items()})}
        result['contexts'][context] = rows
    for name, value in errors.items():
        if value > (1e-6 if name == 'unmasked_identity' else 1e-5):
            raise RuntimeError(f'Channel identity failed: {name}={value}')
    result['maximum_errors'] = errors
    return result


def hashes(dataset, inputs):
    config = load_config(ROOT / f'configs/{dataset}_full_panel.yaml')
    files = [*sorted((ROOT/'src/sampling_cliff').glob('*.py')), *sorted((ROOT/'tests').glob('*.py')),
             *sorted((ROOT/'vendor').rglob('*.py')), PROTOCOL, RUN/'idea_card.md', RUN/'variant_spec.json',
             RUN/'command.sh', ROOT/f'configs/{dataset}_full_panel.yaml', *inputs]
    files += [ROOT/config['paths'][name] for name in ('events','node_features','edge_features','checkpoint')]
    return {str(p.relative_to(ROOT)): sha256_file(p) for p in dict.fromkeys(files)}


def prepare(dataset):
    config, data, frozen = _load(dataset)
    old_path = RESULTS/f'{dataset}_cancellation_condition_features.json'
    prior_path = RESULTS/f'{dataset}_cancellation_condition_outcomes.json'
    old = json.loads(old_path.read_text())
    inputs = [*sorted(BASE.glob(f'{dataset}_*selection.json')), *sorted(RESULTS.glob(f'{dataset}_*selection.json'))]
    inputs = [p for p in inputs if 'cancellation_channels' not in p.name]
    contexts, targets = previous_contexts(inputs)
    probes, manifest = select_boundary_probes(data.events, frozen.neighbor_finder, dataset=dataset,
        seed=int(config['seed']), test_start_ratio=.85, target_count=len(data.events), k=10)
    selected = [p for p in probes if p.context_node not in contexts and p.target.event_id not in targets][:100]
    if len(selected) != 100:
        raise RuntimeError('Fewer than 100 new eligible contexts; no silent replacement')
    selection = RESULTS/f'{dataset}_cancellation_channels_selection.json'
    output = RESULTS/f'{dataset}_cancellation_channels_plans.json'
    if selection.exists() or output.exists():
        raise RuntimeError('Never overwrite channel selection/plans')
    _save(selection, {'dataset': dataset, 'method': manifest['method'], 'seed':config['seed'],
        'probes':[p.to_dict() for p in selected], 'excluded_contexts':sorted(contexts), 'excluded_targets':sorted(targets),
        'previous_selection_hashes':{str(p.relative_to(ROOT)):sha256_file(p) for p in inputs}})
    new = []
    start = time.monotonic()
    for index, probe in enumerate(selected):
        sampler = plan_gate_case(frozen, probe)
        new.append(exact.plan_case(frozen, data.events, probe, sampler['windows'], sampler['panel']))
        if (index+1)%10 == 0:
            print(json.dumps({'stage':'channel_prepare','dataset':dataset,'completed':index+1,'seconds':time.monotonic()-start}),flush=True)
    source = {'dataset':dataset, 'development':old['cases'], 'replication':new,
              'git_head':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
              'provenance':hashes(dataset,[old_path,prior_path,*inputs,selection])}
    _save(output, source)
    with tarfile.open(str(output)+'.sources.tar.gz','w:gz') as archive:
        for relative in source['provenance']:
            p = ROOT/relative
            if p.suffix not in ('.npy','.csv','.pth'):
                archive.add(p,arcname=relative)


def lock():
    if LOCK.exists():
        raise RuntimeError('Never overwrite global channel lock')
    sources = {}
    for dataset in ('wikipedia','reddit'):
        path = RESULTS/f'{dataset}_cancellation_channels_plans.json'
        source = json.loads(path.read_text())
        if len(source['development'])!=100 or len(source['replication'])!=100:
            raise RuntimeError('Incomplete channel plans')
        for relative, digest in source['provenance'].items():
            if sha256_file(ROOT/relative)!=digest:
                raise RuntimeError(f'Source changed before channel lock: {relative}')
        sources[dataset] = sha256_file(path)
    _save(LOCK, {'created_at':datetime.now(timezone.utc).isoformat(), 'plans_sha256':sources,
                 'protocol_sha256':sha256_file(PROTOCOL)})


def read_plans(dataset):
    locked = json.loads(LOCK.read_text())
    path = RESULTS/f'{dataset}_cancellation_channels_plans.json'
    if sha256_file(path)!=locked['plans_sha256'][dataset] or sha256_file(PROTOCOL)!=locked['protocol_sha256']:
        raise RuntimeError('Channel plans/protocol changed after lock')
    source = json.loads(path.read_text())
    for relative, digest in source['provenance'].items():
        if sha256_file(ROOT/relative)!=digest:
            raise RuntimeError(f'Locked channel source/asset changed: {relative}')
    return source


def evaluate(dataset, split, smoke=False):
    source = read_plans(dataset)
    _, _, frozen = _load(dataset)
    prior = json.loads((RESULTS/f'{dataset}_cancellation_condition_outcomes.json').read_text())['cases'] if split=='development' else None
    path = RESULTS/f'{dataset}_cancellation_channels_{split}_{"smoke2" if smoke else "outcomes"}.json'
    if path.exists():
        raise RuntimeError('Never overwrite channel outcomes')
    result = {'dataset':dataset,'split':split,'lock_sha256':sha256_file(LOCK),'cases':[]}
    start = time.monotonic()
    cases = source[split][:2] if smoke else source[split]
    for index, planned in enumerate(cases):
        if prior is not None and prior[index]['target_event_id']!=planned['probe']['target']['event_id']:
            raise RuntimeError('Prior case misalignment')
        result['cases'].append(evaluate_case(frozen,planned, None if prior is None else prior[index]))
        if (index+1)%10==0:
            print(json.dumps({'stage':'channel_evaluate','dataset':dataset,'split':split,'completed':index+1,'seconds':time.monotonic()-start}),flush=True)
            _save(str(path)+'.progress.json',result)
    result['elapsed_seconds'] = time.monotonic()-start
    _save(path,result)


def summarize(outcomes, context='old'):
    result = {'case_count':len(outcomes['cases']), 'arms':{}, 'context':context}
    full_positive_queries = 0
    for arm, bits in ARMS.items():
        rates, retention, opposition = [], [], []
        count, queries, eligible, retained = 0,0,0,0
        for case in outcomes['cases']:
            rows = [r for r in case['contexts'][context].values() if r['eligible']]
            positive = [r for r in rows if r['cells']['7']['qualified']]
            qual = [r['cells'][str(bits)]['qualified'] for r in rows]
            if rows:
                rates.append(float(np.mean(qual)))
                opposition.append(float(np.mean([r['cells'][str(bits)]['opposed_meaningful'] for r in rows])))
            if positive:
                retention.append(float(np.mean([r['cells'][str(bits)]['qualified'] for r in positive])))
            count += sum(qual); queries += int(any(qual)); eligible += len(rows)
            retained += sum(r['cells'][str(bits)]['qualified'] for r in positive)
        full_positive_queries = len(retention)
        result['arms'][arm] = {'bits':bits,'eligible_events':eligible,'qualified_events':count,
            'qualified_queries':queries,'rate':exact.rate_record(rates),'retention':exact.rate_record(retention),
            'retained_full_positive_events':retained,'meaningful_opposition_rate':exact.rate_record(opposition),
            'existence_gate':queries>=10}
    paired = []
    for case in outcomes['cases']:
        rows = [r for r in case['contexts'][context].values() if r['eligible'] and r['cells']['7']['qualified']]
        if rows:
            paired.append(float(np.mean([int(r['cells']['6']['qualified'])-int(r['cells']['1']['qualified']) for r in rows])))
    result['fixed_attention_minus_attention_only_retention'] = exact.rate_record(paired)
    r = result['arms']['fixed_attention']['retention']
    result['substantial_fixed_attention_retention_gate'] = bool(full_positive_queries>=30 and r['mean'] is not None
        and r['mean']>=.5 and r['bootstrap_95_interval'][0]>.3)
    result['maximum_errors'] = {key:max(c['maximum_errors'][key] for c in outcomes['cases'])
                               for key in outcomes['cases'][0]['maximum_errors']}
    terms = {}
    for bits in range(1,8):
        values = [r['factorial_ea'][str(bits)] for c in outcomes['cases'] for r in c['contexts'][context].values() if r['eligible']]
        terms[str(bits)] = {'median_signed':float(np.median(values)), 'median_absolute':float(np.median(np.abs(values))),
                           'absolute_p90':float(np.quantile(np.abs(values),.9))}
    result['factorial_ea_logit_descriptive'] = terms
    modulation = {}
    for arm,bits in ARMS.items():
        query_count,event_count=0,0
        for c in outcomes['cases']:
            local=0
            for key,row in c['contexts']['old'].items():
                a,b=row['cells'][str(bits)],c['contexts']['new'][key]['cells'][str(bits)]
                local+=int(a['qualified']!=b['qualified'] and abs(a['recursive_gain']-b['recursive_gain'])>=.01)
            query_count+=int(local>0);event_count+=local
        modulation[arm]={'queries':query_count,'events':event_count}
    result['sampling_modulation'] = modulation
    return result


def analyze():
    result={'datasets':{},'lock_sha256':sha256_file(LOCK)}
    for dataset in ('wikipedia','reddit'):
        result['datasets'][dataset]={}
        for split in ('development','replication'):
            path=RESULTS/f'{dataset}_cancellation_channels_{split}_outcomes.json'
            out=json.loads(path.read_text())
            smoke=json.loads((RESULTS/f'{dataset}_cancellation_channels_{split}_smoke2.json').read_text())
            if smoke['cases']!=out['cases'][:2]:
                raise RuntimeError('Channel smoke/full mismatch')
            result['datasets'][dataset][split]={ctx:summarize(out,ctx) for ctx in ('old','new')}
    conditions=('fixed_attention','attention_only','value_only','root_only')
    result['replicated_existence_gates']={arm:all(result['datasets'][d][s]['old']['arms'][arm]['existence_gate']
        for d in ('wikipedia','reddit') for s in ('development','replication')) for arm in conditions}
    result['replicated_substantial_fixed_attention_retention']=all(result['datasets'][d][s]['old']['substantial_fixed_attention_retention_gate']
        for d in ('wikipedia','reddit') for s in ('development','replication'))
    result['fixed_attention_retention_consistently_higher_than_attention_only']=all(
        result['datasets'][d][s]['old']['fixed_attention_minus_attention_only_retention']['bootstrap_95_interval'][0]>0
        for d in ('wikipedia','reddit') for s in ('development','replication'))
    _save(RESULTS/'tgat_cancellation_channels_analysis.json',result)
    print(json.dumps({'gates':result['replicated_existence_gates'],
        'substantial_fixed_attention_retention':result['replicated_substantial_fixed_attention_retention']},indent=2))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=('prepare','lock','evaluate','analyze'))
    parser.add_argument('--dataset',choices=('wikipedia','reddit'))
    parser.add_argument('--split',choices=('development','replication'))
    parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args()
    if args.stage=='prepare': prepare(args.dataset)
    elif args.stage=='lock': lock()
    elif args.stage=='evaluate': evaluate(args.dataset,args.split,args.smoke)
    else: analyze()

if __name__=='__main__':
    main()

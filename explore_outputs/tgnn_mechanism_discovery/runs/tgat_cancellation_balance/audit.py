"""Independent membership/label/fit/metric audit; no experiment metric helpers."""
from datetime import datetime
from pathlib import Path
import hashlib
import json
import re

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
BASE = ROOT / 'explore_outputs/tgnn_mechanism_discovery'
RESULTS = BASE / 'results'
RUN = BASE / 'runs/tgat_cancellation_balance'
SEED = 20261015


def load(path):
    return json.loads(path.read_text())


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


def close(a, b, atol=1e-12):
    np.testing.assert_allclose(a, b, atol=atol, rtol=0)


def label(raw):
    d0, dp, dc, da = (raw[k] for k in ('d0', 'dp', 'dc', 'da'))
    ep, ec, ea = dp - d0, dc - d0, da - d0
    recursive = max(abs(ep), abs(ec)) - abs(ea)
    total = max(abs(dp), abs(dc)) - abs(da)
    answer = (raw['eligible'] and ep * ec < 0 and abs(ep) >= .01 and abs(ec) >= .01
              and recursive >= .01 and total >= .01)
    for k, v in [('ep', ep), ('ec', ec), ('ea', ea), ('recursive_gain', recursive),
                 ('total_gain', total), ('interaction', ea - ep - ec)]:
        close(raw[k], v)
    assert raw['qualified'] == answer
    return bool(answer)


def refit(cases, extra):
    x, y, w = [], [], []
    for case in cases:
        for row in case:
            x.append(row['controls'] + ([row['score']] if extra else []))
            y.append(row['label'])
            w.append(1 / len(case))
    x, y, w = np.asarray(x), np.asarray(y), np.asarray(w)
    w /= sum(w)
    mean = np.average(x, axis=0, weights=w)
    scale = np.sqrt(np.average((x - mean) ** 2, axis=0, weights=w))
    scale[scale < 1e-12] = 1
    design = np.column_stack([np.ones(len(x)), (x - mean) / scale])
    beta = np.zeros(design.shape[1])
    for _ in range(2000):
        p = 1 / (1 + np.exp(-np.clip(design @ beta, -35, 35)))
        update = np.sum((w * (p - y))[:, None] * design, axis=0)
        update[1:] += .01 * beta[1:]
        beta -= .1 * update
    return mean, scale, beta


def mean_interval(values):
    if not values:
        return None, None
    values = np.asarray(values)
    ids = np.random.default_rng(SEED).integers(len(values), size=(10000, len(values)))
    return float(values.mean()), np.quantile(values[ids].mean(axis=1), [.025, .975])


def check_mean(values, record):
    mean, interval = mean_interval(values)
    assert record['context_count'] == len(values)
    if not values:
        assert record['mean'] is None and record['bootstrap_95_interval'] is None
    else:
        close(mean, record['mean'])
        close(interval, record['bootstrap_95_interval'])


def auc_interval(cases, score):
    # Rank arithmetic, rather than the runner's pairwise comparison broadcast.
    pos = [np.asarray([r[score] for r in q if r['label']]) for q in cases]
    neg = [np.sort([r[score] for r in q if not r['label']]) for q in cases]
    wins = np.zeros((len(cases), len(cases)))
    for i, p in enumerate(pos):
        for j, n in enumerate(neg):
            lo, hi = np.searchsorted(n, p, 'left'), np.searchsorted(n, p, 'right')
            wins[i, j] = np.sum((lo + hi) / 2)
    pc, nc = np.array(list(map(len, pos))), np.array(list(map(len, neg)))
    if pc.sum() * nc.sum() == 0:
        return None, None
    ids = np.random.default_rng(SEED).integers(len(cases), size=(10000, len(cases)))
    counts = np.array([np.bincount(row, minlength=len(cases)) for row in ids])
    denominator = (counts @ pc) * (counts @ nc)
    numerator = np.sum((counts @ wins) * counts, axis=1)
    boot = numerator[denominator > 0] / denominator[denominator > 0]
    return float(wins.sum() / (pc.sum() * nc.sum())), np.quantile(boot, [.025, .975])


def rows(plans, outcomes):
    result = []
    for p, o in zip(plans, outcomes):
        assert p['probe']['target']['event_id'] == o['target_event_id']
        case = []
        for event in p['panel']:
            key = str(event)
            raw = o['contexts']['old'][key]['physical']
            answer = label(raw)
            feature = p['events'][key]
            counts = [sum(z['group'] in groups for z in feature['paths'])
                      for groups in ((0, 1), (2, 3))]
            score = 2 * min(counts) / sum(counts) if sum(counts) else 0.
            if 'balance' in feature:
                assert feature['balance']['endpoint_counts'] == counts
                assert feature['balance']['score'] == score
                assert feature['balance']['group'] == ('high' if score >= .5 else 'low')
            assert feature['eligible'] == raw['eligible']
            if feature['eligible']:
                case.append({'event_id': event, 'controls': feature['control_features'],
                             'score': score, 'label': answer})
        result.append(case)
    return result


def main():
    models = load(RESULTS / 'tgat_cancellation_balance_models.json')
    lock = load(RESULTS / 'tgat_cancellation_balance_lock.json')
    analysis = load(RESULTS / 'tgat_cancellation_balance_analysis.json')
    assert lock['protocol_sha256'] == sha(BASE / 'PREREG_TGAT_CANCELLATION_BALANCE.md')
    assert lock['model_sha256'] == sha(RESULTS / 'tgat_cancellation_balance_models.json')
    assert analysis['lock_sha256'] == sha(RESULTS / 'tgat_cancellation_balance_lock.json')
    development = []
    for dataset in ('wikipedia', 'reddit'):
        plans = load(RESULTS / f'{dataset}_exact_cancellation_plans.json')['cases']
        outcomes = load(RESULTS / f'{dataset}_exact_cancellation_outcomes.json')['cases']
        development += rows(plans, outcomes)
    for name, extra in (('baseline', False), ('with_balance', True)):
        mean, scale, beta = refit(development, extra)
        model = models['models'][name]
        close(mean, model['mean'])
        close(scale, model['scale'])
        close(beta, [model['intercept'], *model['coefficients']])

    # Independent unmasked native membership reconstruction for EVERY new query.
    from sampling_cliff.history_prediction import _load, _probe
    from sampling_cliff.gate_clock import capture_gate
    result = {'status': 'PASS', 'script_sha256': sha(Path(__file__)),
              'analysis_sha256': sha(RESULTS / 'tgat_cancellation_balance_analysis.json'), 'datasets': {}}
    for dataset in ('wikipedia', 'reddit'):
        fp = RESULTS / f'{dataset}_cancellation_balance_features.json'
        features = load(fp)
        assert sha(fp) == lock['datasets'][dataset]['features_sha256']
        for relative, digest in features['provenance'].items():
            assert sha(ROOT / relative) == digest, relative
        selection = load(RESULTS / f'{dataset}_cancellation_balance_selection.json')
        old_contexts, old_targets = set(selection['excluded_contexts']), set(selection['excluded_targets'])
        for relative, digest in selection['inventory_sha256'].items():
            assert sha(ROOT / relative) == digest, relative
            text = (ROOT / relative).read_text()
            independent_targets = set(map(int, re.findall(r'"target_event_id"\s*:\s*(\d+)', text)))
            independent_targets.update(map(int, re.findall(r'"target"\s*:\s*\{[^}]*"event_id"\s*:\s*(\d+)', text)))
            independent_contexts = set(map(int, re.findall(r'"context_node"\s*:\s*(\d+)', text)))
            # Query metadata anywhere in the artifact must be represented in exclusions.
            assert independent_targets <= old_targets, relative
            assert independent_contexts <= old_contexts, relative
        assert len(features['cases']) == 100
        probes = [p['probe'] for p in features['cases']]
        assert len({p['context_node'] for p in probes}) == 100
        assert not {p['context_node'] for p in probes} & old_contexts
        assert not {p['target']['event_id'] for p in probes} & old_targets
        assert probes == selection['probes']
        outcomes = load(RESULTS / f'{dataset}_cancellation_balance_outcomes.json')
        smoke = load(RESULTS / f'{dataset}_cancellation_balance_smoke2.json')
        assert outcomes['cases'][:2] == smoke['cases']
        assert outcomes['lock_sha256'] == smoke['lock_sha256'] == sha(RESULTS / 'tgat_cancellation_balance_lock.json')
        assert datetime.fromisoformat(smoke['started_at']) > datetime.fromisoformat(lock['created_at'])
        assert datetime.fromisoformat(outcomes['started_at']) > datetime.fromisoformat(lock['created_at'])
        cases = rows(features['cases'], outcomes['cases'])
        _, _, frozen = _load(dataset)
        count = 0
        for plan, actual in zip(features['cases'], outcomes['cases']):
            probe = _probe(plan['probe'])
            native = capture_gate(frozen, probe, plan['windows'][0], probe.crossing_outside_time)
            close(native['logit'], plan['baseline_logits'][0], 1e-6)
            for event in plan['panel']:
                paths = []
                for g, group in enumerate(native['lower']):
                    for r, ids in enumerate(group['ids']):
                        if event not in ids:
                            continue
                        root_event = 0 if g % 2 == 0 else int(native['root_ids'][g // 2, r])
                        if g % 2 and root_event in (0, event):
                            continue
                        paths.append((g, r))
                feature = plan['events'][str(event)]
                assert paths == [(p['group'], p['row']) for p in feature['paths']]
                for context in ('old', 'new'):
                    label(actual['contexts'][context][str(event)]['physical'])
                count += 1
            for name, error in actual['maximum_errors'].items():
                assert error <= (1e-6 if name == 'unmasked_identity' else 1e-5)
        errors = {key: [] for key in models['models']}
        groups = {'low': [], 'high': []}
        qualified_queries = sum(any(r['label'] for r in q) for q in cases)
        for plan, case in zip(features['cases'], cases):
            for row in case:
                for name, model in models['models'].items():
                    x = np.asarray(row['controls'] + ([row['score']] if name == 'with_balance' else []))
                    logit = model['intercept'] + ((x - model['mean']) / model['scale']) @ model['coefficients']
                    pred = float(1 / (1 + np.exp(-np.clip(logit, -35, 35))))
                    close(pred, plan['events'][str(row['event_id'])]['balance']['predictions'][name])
                    row[name] = pred
            if case:
                for name in errors:
                    errors[name].append(float(np.mean([(r[name] - r['label']) ** 2 for r in case])))
            for g in groups:
                labels = [r['label'] for r in case if ('high' if r['score'] >= .5 else 'low') == g]
                if labels:
                    groups[g].append(float(np.mean(labels)))
        summary = analysis['datasets'][dataset]
        for key in ('score', *models['models']):
            auc, interval = auc_interval(cases, key)
            close(auc, summary['auc'][key]['auc'])
            close(interval, summary['auc'][key]['cluster_bootstrap_95_interval'])
        for name, values in errors.items():
            check_mean(values, summary['brier'][name])
        improvement = [a - b for a, b in zip(errors['baseline'], errors['with_balance'])]
        check_mean(improvement, summary['brier_improvement'])
        for g, values in groups.items():
            check_mean(values, summary['groups'][g])
        auc, ci = auc_interval(cases, 'score')
        _, bci = mean_interval(improvement)
        gate = bool(qualified_queries >= 10 and min(map(len, groups.values())) >= 20
                    and auc >= .65 and ci[0] > .5 and bci[0] > 0
                    and models['models']['with_balance']['coefficients'][-1] > 0)
        assert gate == summary['condition_gate']
        assert qualified_queries == summary['exact_cancellation']['qualified_contexts']
        result['datasets'][dataset] = {'new_queries': 100, 'native_memberships_checked': count,
            'score_auc': auc, 'condition_gate': gate, 'prior_artifacts_checked': len(selection['inventory_sha256']),
            'excluded_contexts': len(old_contexts), 'excluded_targets': len(old_targets), 'smoke_exact_repeat': True}
    assert analysis['replicated_condition'] == all(r['condition_gate'] for r in result['datasets'].values())
    output = RESULTS / 'tgat_cancellation_balance_audit.json'
    assert not output.exists()
    output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()

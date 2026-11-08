"""Two-stage actual layer AGOP experiment. See frozen PROTOCOL.md."""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path
import resource
import sys
import time

import numpy as np
import pandas as pd
from scipy.sparse.linalg import LinearOperator, eigsh
import torch

import features as f

HERE = Path(__file__).resolve().parent
SEED = 2026110801
BITS = ((np.arange(256)[:, None] >> np.arange(8)) & 1).astype(float)
CHOICES = [sum(1 << i for i in c) for c in itertools.combinations(range(8), 3)]
SINGLES = [255 ^ (1 << i) for i in range(8)]
CALIBRATION = [255]+SINGLES
METHODS = [cut+'--'+out for cut, outputs in f.OUTPUTS.items() for out in outputs]


def save(name, value):
    p = HERE/name; p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')


def read(name):
    return json.loads((HERE/name).read_text())


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def lock(paths, **extra):
    return {'files': {str(p): sha(p) for p in paths}, **extra}


def verify(name='SOURCE_LOCK.json'):
    for p, digest in read(name)['files'].items():
        assert sha(p) == digest, p


def all_cases(split=None):
    return [c for c in read('CASES.json')['cases'] if split is None or c['split'] == split]


def selection(scores):
    order = sorted(range(56), key=lambda i: (float(scores[i]), tuple(np.flatnonzero(BITS[CHOICES[i]]))))
    best = CHOICES[order[0]]
    others = [CHOICES[i] for i in order if (CHOICES[i]^best).bit_count() == 2][:7]
    return {'initial': best, 'probes': [best]+others, 'scores': scores.tolist()}


def expected_random(errors, k):
    v = np.sort(errors); n = len(v)
    weights = np.array([math.comb(n-r-1, k-1)/math.comb(n, k) for r in range(n-k+1)])
    assert abs(weights.sum()-1) < 1e-12
    return float(weights @ v[:len(weights)])


def ratio(numerator, denominator):
    return float(numerator/denominator) if denominator > 1e-24 else None


def prepare():
    data = pd.read_csv(f.PARENT/'data/ml_wikipedia.csv')
    groups = json.loads((f.PREVIOUS/'CASES.json').read_text())['groups']
    pools = json.loads((f.PREVIOUS/'CANDIDATES.json').read_text())['cases']
    cases = []
    for group in groups:
        for n, original in enumerate(group['cases'][8:14]):
            c = dict(original, split='dev' if n < 3 else 'validation')
            rows = data[data.idx.isin(pools[c['id']])].sort_values(['ts', 'idx'])
            selected = set()
            for node in [c['source'], c['destination']]:
                incident = rows[(rows.u == node) | (rows.i == node)]
                if len(incident):
                    selected.add(int(incident.iloc[-1]['idx']))
            for event in reversed(rows.idx.tolist()):
                if len(selected) == 8:
                    break
                selected.add(int(event))
            assert len(selected) == 8
            chosen = data[data.idx.isin(selected)]
            assert (chosen.idx <= c['stop']).all() and (chosen.ts < c['timestamp']).all()
            c['events'] = sorted(selected)
            c['nodes'] = sorted(set(chosen.u.tolist()+chosen.i.tolist()+[0, c['source'], c['destination']]))
            rng = np.random.default_rng(SEED+int(c['id']))
            c['fit_contexts'] = [255]+[int(x) for x in rng.choice(SINGLES, 4, replace=False)]
            two = [m for m in range(256) if m.bit_count() == 6]
            c['held_contexts'] = [int(x) for x in rng.choice(two, 4, replace=False)]
            cases.append(c)
    assert len(cases) == 18 and len(METHODS) == 32
    assert abs(expected_random(np.array([1., 2., 3.]), 2)-4/3) < 1e-12
    save('CASES.json', {'cases': cases, 'methods': METHODS, 'seed': SEED})
    paths = [HERE/n for n in ['run.py', 'features.py', 'PROTOCOL.md', 'COMPARABILITY_REPORT.md', 'SCIENTIFIC_CHANGELOG.md', 'CASES.json']]
    paths += [f.PARENT/n for n in ['native.py', 'frozen_model.pth', 'data/ml_wikipedia.csv', 'data/ml_wikipedia.npy', 'data/ml_wikipedia_node.npy']]
    paths += list((f.SOURCE/'model').glob('*.py'))+list((f.SOURCE/'modules').glob('*.py'))
    paths += [f.SOURCE/'utils/utils.py', f.PREVIOUS/'CASES.json', f.PREVIOUS/'CANDIDATES.json']
    paths += [f.PREVIOUS/'states'/f"{c['stop']}.pt" for c in cases]
    paths += [f.PREVIOUS/'native'/f"{c['id']}.json" for c in cases]
    save('SOURCE_LOCK.json', lock(paths, python=sys.version, torch=torch.__version__, numpy=np.__version__, device='cpu', threads=1))
    print(json.dumps({'cases': len(cases), 'pairs': len(METHODS), 'prepared': True}), flush=True)


def basis(jac, seed):
    F = np.ascontiguousarray(jac.reshape(-1, jac.shape[-1])/np.sqrt(len(jac)))
    diagonal = np.sum(F*F, axis=0); trace = float(diagonal.sum()); d = len(diagonal)
    if trace < 1e-24:
        return np.empty((d, 0)), np.array([]), diagonal, 0.
    operator = LinearOperator((d, d), matvec=lambda v: F.T @ (F @ v), dtype=np.float64)
    eig, axes = eigsh(operator, k=4, which='LA', tol=1e-8, maxiter=2000,
                     v0=np.random.default_rng(seed).normal(size=d))
    order = np.argsort(eig)[::-1]; eig, axes = eig[order], axes[:, order]
    keep = eig > max(eig[0]*1e-10, 1e-20)
    eig, axes = eig[keep], axes[:, keep]
    residual = float(np.linalg.norm(F.T @ (F @ axes)-axes*eig)/max(np.linalg.norm(axes*eig), 1e-20))
    assert residual < 1e-6 and np.allclose(axes.T @ axes, np.eye(len(eig)), atol=1e-9)
    return axes, eig, diagonal, residual


def save_states(case, states, reference):
    arrays = {'s'+str(mask)+'__'+k: v for mask, state in states.items() for k, v in f.serialize_state(state).items()}
    arrays.update({'ref__'+k: reference[k].numpy() for k in f.OUT_KEYS})
    p = HERE/'states'/f"{case['id']}.npz"; p.parent.mkdir(exist_ok=True)
    np.savez_compressed(p, **arrays)
    return p


def load_states(case):
    a = np.load(HERE/'states'/f"{case['id']}.npz")
    states = {}
    for mask in CALIBRATION+case['held_contexts']:
        prefix = 's'+str(mask)+'__'
        states[mask] = f.deserialize_state({k[len(prefix):]: a[k] for k in a.files if k.startswith(prefix)})
    return states, {k: a['ref__'+k] for k in f.OUT_KEYS}


def geometry():
    verify(); start = time.perf_counter(); paths = []; summaries = []
    for case in all_cases():
        began = time.perf_counter(); host = f.Host(f.PARENT/'frozen_model.pth', stop=case['stop'])
        states = {m: f.native_state(host, case, m) for m in CALIBRATION+case['held_contexts']}
        with torch.no_grad():
            memory = torch.load(f.PREVIOUS/'states'/f"{case['stop']}.pt", map_location='cpu', weights_only=True)
            reference = f.capture(host, case, memory, case['nodes'])
            cached = json.loads((f.PREVIOUS/'native'/f"{case['id']}.json").read_text())['logit']
            assert abs(float(reference['logit'])-cached) < 1e-9
        paths.append(save_states(case, states, reference)); del memory
        full = states[255]; factors = {}; records = {}; audits = []
        for cut, outputs in f.OUTPUTS.items():
            t0 = time.perf_counter()
            parity = 0.
            with torch.no_grad():
                for st in states.values():
                    value = f.input_value(st, cut)
                    output = f.forward(host, cut, value, st)
                    parity = max(parity, max(float((output[o]-st[o]).abs().max()) for o in outputs))
            assert parity < 1e-9, (case['id'], cut, parity)
            X = torch.stack([f.compact(cut, f.input_value(states[m], cut)) for m in case['fit_contexts']])
            Y = {o: [] for o in outputs}; J = {o: [] for o in outputs}
            for x in X:
                ys, js = f.jacobians(host, cut, x, full)
                for o in outputs:
                    Y[o].append(ys[o]); J[o].append(js[o])
            Y = {o: np.stack(v) for o, v in Y.items()}; J = {o: np.stack(v) for o, v in J.items()}
            factors[cut+'__X'] = X.numpy()
            # The same four unseen feature states for every output of this cut.
            heldJ = {o: [] for o in outputs}
            for mask in case['held_contexts']:
                x = f.compact(cut, f.input_value(states[mask], cut))
                _, js = f.jacobians(host, cut, x, full)
                for o in outputs:
                    heldJ[o].append(js[o])
            heldJ = {o: np.stack(v) for o, v in heldJ.items()}
            rng = np.random.default_rng(SEED+int(case['id'])+list(f.OUTPUTS).index(cut))
            d = rng.normal(size=len(X[0])); d /= np.linalg.norm(d)
            fd = {o: [] for o in outputs}
            with torch.no_grad():
                for rel in [1e-5, 1e-6]:
                    step = rel*max(float(X[0].norm()), 1.)
                    plus = f.compact_forward(host, cut, X[0]+step*f.tensor(d), full)
                    minus = f.compact_forward(host, cut, X[0]-step*f.tensor(d), full)
                    for o in outputs:
                        actual = (plus[o].numpy()-minus[o].numpy())/(2*step)
                        predicted = J[o][0] @ d
                        error = float(np.max(abs(actual-predicted)))
                        tol = 1e-7+1e-4*float(np.max(abs(predicted)))
                        fd[o].append({'relative_step': rel, 'max_error': error, 'tolerance': tol, 'pass': error <= tol})
            compression_error = 0.
            if cut == 'pre_encoder':
                raw = f.input_value(full, cut).clone().requires_grad_(True)
                p = f.forward(host, cut, raw, full)['probability']
                rawgrad = torch.autograd.grad(p.sum(), raw)[0].detach().numpy()
                reconstructed = f.lift_direction(cut, J['probability'][0, 0])
                compression_error = float(np.max(abs(rawgrad-reconstructed)))
                assert compression_error < 1e-10
            for o in outputs:
                method = cut+'--'+o
                U, eig, diag, residual = basis(J[o], SEED+int(case['id']))
                factors[method+'__J'] = J[o]; factors[method+'__Y'] = Y[o]; factors[method+'__U'] = U
                pdiag = f.physical_diagonal(cut, diag)
                coordinates = np.argsort(-pdiag, kind='stable')[:U.shape[1]]
                same_energy = float(np.sum(heldJ[o]**2)); penergy = float(np.sum(heldJ['probability']**2))
                capture = ratio(float(np.sum((heldJ[o] @ U)**2)), same_energy)
                pcapture = ratio(float(np.sum((heldJ['probability'] @ U)**2)), penergy)
                diag_capture = ratio(sum(f.selected_coordinate_energy(cut, j, coordinates) for j in heldJ[o]), same_energy)
                diag_pcapture = ratio(sum(f.selected_coordinate_energy(cut, j, coordinates) for j in heldJ['probability']), penergy)
                hx = f.compact(cut, f.input_value(states[case['held_contexts'][0]], cut))
                local_nrmse = None
                if U.shape[1]:
                    direction = f.tensor(U[:, 0]); step = 1e-4*max(float(hx.norm()), 1.)
                    with torch.no_grad():
                        hp = f.compact_forward(host, cut, hx+step*direction, full)[o].numpy()
                        hm = f.compact_forward(host, cut, hx-step*direction, full)[o].numpy()
                    actual = (hp-hm)/2; predicted = step*(heldJ[o][0] @ U[:, 0])
                    local_nrmse = ratio(float(np.linalg.norm(actual-predicted)), float(np.linalg.norm(actual)))
                rec = {'case': case['id'], 'split': case['split'], 'input': cut, 'output': o, 'method': method,
                       'input_dim': len(f.input_value(full, cut)), 'stored_dim': J[o].shape[-1],
                       'output_dim': J[o].shape[1], 'retained_rank': U.shape[1],
                       'held_own_capture': capture, 'held_probability_capture': pcapture,
                       'diagonal_own_capture': diag_capture, 'diagonal_probability_capture': diag_pcapture,
                       'random_expected_capture': U.shape[1]/len(f.input_value(full, cut)),
                       'top4_fit_energy': ratio(float(eig.sum()), float(diag.sum())),
                       'local_probe_nrmse': local_nrmse, 'fd_pass': all(v['pass'] for v in fd[o]),
                       'native_parity_max_error': parity, 'eigen_residual': residual,
                       'compression_max_error': compression_error}
                summaries.append(rec); records[method] = {**rec, 'eigenvalues': eig.tolist(), 'finite_differences': fd[o]}
            print(json.dumps({'phase': 'geometry', 'case': case['id'], 'input': cut,
                              'seconds': time.perf_counter()-t0, 'total_seconds': time.perf_counter()-start}), flush=True)
        p = HERE/'geometry'/f"{case['id']}.npz"; p.parent.mkdir(exist_ok=True)
        np.savez_compressed(p, **factors)
        q = f"geometry/{case['id']}.json"; save(q, records)
        paths += [p, HERE/q]
        del host, factors, states
        assert time.perf_counter()-start < 1800, 'Frozen geometry compute budget exhausted'
    frame = pd.DataFrame(summaries); frame.to_csv(HERE/'geometry_per_case.csv', index=False)
    frame.groupby(['input', 'output']).mean(numeric_only=True).to_csv(HERE/'geometry_summary.csv')
    paths += [HERE/'geometry_per_case.csv', HERE/'geometry_summary.csv']
    save('GEOMETRY_LOCK.json', lock(paths, seconds=time.perf_counter()-start,
         max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
         fd_pass=int(frame.fd_pass.sum()), pair_cases=len(frame), stage2_not_started=True))


def select_events():
    verify(); verify('GEOMETRY_LOCK.json'); paths = []; start = time.perf_counter()
    for case in all_cases():
        host = f.Host(f.PARENT/'frozen_model.pth', stop=case['stop'])
        states, reference = load_states(case); full = states[255]
        geometry = np.load(HERE/'geometry'/f"{case['id']}.npz")
        choices = {}; all_scores = {}; matrix_diagnostics = {}
        deleted = 1-BITS[CHOICES]
        for cut, outputs in f.OUTPUTS.items():
            raw = torch.stack([f.input_value(states[m], cut) for m in CALIBRATION]).numpy()
            compact = np.stack([f.compact(cut, f.tensor(v)).numpy() for v in raw])
            changes = compact[1:]-compact[0]; rawchanges = raw[1:]-raw[0]
            xhat = compact[0]+deleted @ changes; rawhat = raw[0]+deleted @ rawchanges
            X = geometry[cut+'__X']
            direct = {o: np.zeros((5, 8, len(reference[o]))) for o in outputs}
            if cut in f.PARTIAL:
                with torch.no_grad():
                    for c, x in enumerate(X):
                        for i, mask in enumerate(SINGLES):
                            output = f.compact_forward(host, cut, f.tensor(x), states[mask])
                            for o in outputs:
                                direct[o][c, i] = output[o].numpy()-geometry[cut+'--'+o+'__Y'][c]
            for o in outputs:
                method = cut+'--'+o
                J = geometry[method+'__J']; Y = geometry[method+'__Y']; U = geometry[method+'__U']
                delta = xhat[None, :, :]-X[:, None, :]
                side = np.einsum('se,ceo->cso', deleted, direct[o])
                residual = Y[:, None, :]+side-reference[o]
                response = np.einsum('cod,csd->cso', J, delta)
                fullscore = np.mean(np.sum((residual+response)**2, axis=-1), axis=0)
                all_scores[method] = fullscore
                projected = np.einsum('cod,dk->cok', J, U)
                lowresponse = np.einsum('cok,csk->cso', projected, delta @ U)
                all_scores[method+'__top4'] = np.mean(np.sum((residual+lowresponse)**2, axis=-1), axis=0)
                # Drop only the feature-metric cross terms; preserve affine and direct terms.
                diag_score = np.zeros(56)
                for c, ctx in enumerate(case['fit_contexts']):
                    diag = f.physical_diagonal(cut, np.sum(J[c]**2, axis=0))
                    rd = rawhat-f.input_value(states[ctx], cut).numpy()
                    diag_score += (np.sum(residual[c]**2, axis=1)+2*np.sum(residual[c]*response[c], axis=1)+(rd**2) @ diag)/5
                all_scores[method+'__diagonal'] = diag_score
                if cut in f.PARTIAL:
                    all_scores[method+'__without_side'] = np.mean(np.sum((Y[:, None, :]-reference[o]+response)**2, axis=-1), axis=0)
                eventJ = np.einsum('cod,ed->coe', J, changes)
                event_metric = np.einsum('coe,cof->ef', eventJ, eventJ)/5
                check = float(np.mean(np.sum(np.einsum('coe,e->co', eventJ, deleted[0])**2, axis=1)))
                assert np.isclose(check, deleted[0] @ event_metric @ deleted[0], rtol=1e-9, atol=1e-9)
                matrix_diagnostics[method] = {'mapped_event_metric': event_metric.tolist(),
                                              'mapping': 'singleton native feature changes, not gate derivatives'}
        all_scores['recency'] = -BITS[CHOICES] @ np.arange(8)
        attr = json.loads((f.PREVIOUS/'native'/f"{case['id']}.json").read_text())
        contributions = np.array([attr['contributions'].get(str(e), 0.) for e in case['events']])
        zref = float(reference['logit'][0]); pref = float(reference['probability'][0])
        logits = BITS[CHOICES] @ contributions
        all_scores['native_lrp_restricted'] = np.logaddexp(0., logits)-pref*logits-(np.logaddexp(0., zref)-pref*zref)
        for name, score in all_scores.items():
            assert np.isfinite(score).all(), name
            choices[name] = selection(score)
        name = f"selections/{case['id']}.json"
        save(name, {'case': case, 'selections': choices, 'geometry_mapping': matrix_diagnostics})
        paths.append(HERE/name)
        print(json.dumps({'phase': 'selection', 'case': case['id'], 'methods': len(choices), 'seconds': time.perf_counter()-start}), flush=True)
        del host
    save('SELECTION_LOCK.json', lock(paths, seconds=time.perf_counter()-start, all_queries_sealed_before_outcomes=True))


def evaluate(split):
    verify(); verify('SELECTION_LOCK.json')
    if split == 'validation':
        verify('DEV_WINNER_LOCK.json')
    started = time.perf_counter(); audits = []
    for case in all_cases(split):
        host = f.Host(f.PARENT/'frozen_model.pth', stop=case['stop'])
        states, reference = load_states(case)
        table = {o: np.empty((256, len(reference[o]))) for o in f.OUT_KEYS}
        for mask in range(256):
            state = states[mask] if mask in states else f.native_state(host, case, mask)
            for o in f.OUT_KEYS:
                table[o][mask] = state[o].numpy()
        errors = []
        for mask in [0, 255, CHOICES[0], CHOICES[-1]]:
            state = f.native_state(host, case, mask)
            errors.append(max(float(np.max(abs(state[o].numpy()-table[o][mask]))) for o in f.OUT_KEYS))
        assert max(errors) < 1e-9
        p = HERE/'outcomes'/f"{case['id']}.npz"; p.parent.mkdir(exist_ok=True)
        np.savez_compressed(p, **table)
        audits.append({'case': case['id'], 'repeat_max_error': max(errors)})
        print(json.dumps({'phase': 'evaluate', 'split': split, 'case': case['id'], 'seconds': time.perf_counter()-started}), flush=True)
        del host
    verify('SELECTION_LOCK.json')
    save(split.upper()+'_EVALUATION.json', {'audits': audits, 'pass': True, 'seconds': time.perf_counter()-started,
         'max_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})


def corr(x, y):
    if np.ptp(x) < 1e-12 or np.ptp(y) < 1e-12:
        return None
    return float(pd.Series(x).rank().corr(pd.Series(y).rank()))


def report(split):
    verify(); verify('SELECTION_LOCK.json'); rows = []
    for case in all_cases(split):
        _, ref = load_states(case); table = np.load(HERE/'outcomes'/f"{case['id']}.npz")
        selections = read(f"selections/{case['id']}.json")['selections']
        errors = abs(table['probability'][:, 0]-ref['probability'][0]); true = errors[CHOICES]
        for method, sel in selections.items():
            scorr = corr(sel['scores'], true)
            for suffix, mask in [('', sel['initial']), ('__replay8', min(sel['probes'], key=lambda m: (errors[m], m)))]:
                rows.append({'case': case['id'], 'split': split, 'stop': case['stop'], 'method': method+suffix,
                    'mask': mask, 'probability_error': float(errors[mask]), 'oracle_regret': float(errors[mask]-min(true)),
                    'logit_error': float(abs(table['logit'][mask, 0]-ref['logit'][0])), 'score_probability_correlation': scorr})
        for method, error in [('random_mean', float(true.mean())), ('random_search8', expected_random(true, 8)),
                              ('random_search17', expected_random(true, 17)), ('oracle', float(true.min()))]:
            rows.append({'case': case['id'], 'split': split, 'stop': case['stop'], 'method': method,
                         'probability_error': error, 'oracle_regret': error-float(true.min())})
    frame = pd.DataFrame(rows); frame.to_csv(HERE/(split+'_per_case.csv'), index=False)
    summary = frame.groupby('method')[['probability_error', 'oracle_regret', 'logit_error', 'score_probability_correlation']].mean().sort_values('probability_error')
    summary.to_csv(HERE/(split+'_summary.csv'))
    if split == 'dev':
        winner = sorted(METHODS, key=lambda m: (summary.loc[m, 'probability_error'], m))[0]
        save('DEV_WINNER.json', {'winner': winner, 'criterion': 'development initial error, full metric 32 pairs only',
             'validation_outcomes_unread': True, 'ranking': summary.loc[METHODS].probability_error.sort_values().to_dict()})
        save('DEV_WINNER_LOCK.json', lock([HERE/'DEV_WINNER.json', HERE/'dev_summary.csv']))
    print(summary.loc[METHODS].sort_values('probability_error').to_string(), flush=True)
    print(summary.loc[['random_mean', 'random_search8', 'random_search17', 'oracle']].to_string(), flush=True)


if __name__ == '__main__':
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument('phase', choices=['prepare', 'geometry', 'select_events', 'evaluate', 'report'])
    parser.add_argument('--split', default='dev', choices=['dev', 'validation'])
    a = parser.parse_args()
    globals()[a.phase](a.split) if a.phase in {'evaluate', 'report'} else globals()[a.phase]()

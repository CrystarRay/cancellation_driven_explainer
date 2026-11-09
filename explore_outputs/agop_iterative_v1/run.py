"""Run on main; parent experiment/checkpoint are read-only inputs."""
import argparse
import hashlib
import json
from pathlib import Path
import resource
import sys
import time

import numpy as np
import torch

from search import choices, expected_random, iterate

HERE = Path(__file__).resolve().parent
DEFAULT_PARENT = Path('/home/chenruizhang/.paseo/worktrees/1i2uat4y/popular-fish/explore_outputs/agop_layer_pairs_v1')


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Replay:
    def __init__(self, f, host, case, reference, output):
        self.f, self.host, self.case = f, host, case
        self.reference = reference
        self.output = output
        self.states = {}
        self.gradients = 0
        self.parity = []
        self.derivatives = []
        self.started = time.perf_counter()

    def state(self, mask):
        if mask not in self.states:
            self.states[mask] = self.f.native_state(self.host, self.case, mask)
        return self.states[mask]

    def feature(self, mask):
        state = self.state(mask)
        return self.f.compact('pre_encoder', self.f.input_value(state, 'pre_encoder')).numpy()

    def fit(self, contexts):
        vectors, logits, gradients = [], [], []
        for mask in contexts:
            state = self.state(mask)
            x = torch.from_numpy(self.feature(mask).copy()).requires_grad_(True)
            z = self.f.compact_forward(self.host, 'pre_encoder', x, state)['logit'].sum()
            gradient, = torch.autograd.grad(z, x)
            self.gradients += 1
            parity = abs(float(z.detach()) - float(state['logit'][0]))
            assert parity < 1e-9, (mask, parity)
            self.parity.append(parity)
            direction = gradient / max(float(gradient.norm()), 1e-20)
            exact = float(gradient @ direction)
            with torch.no_grad():
                differences = []
                for step in (1e-5, 1e-6):
                    plus = self.f.compact_forward(self.host, 'pre_encoder', x + step * direction, state)['logit']
                    minus = self.f.compact_forward(self.host, 'pre_encoder', x - step * direction, state)['logit']
                    numeric = float((plus - minus) / (2 * step))
                    differences.append(abs(numeric - exact))
            assert max(differences) < 1e-5 + 1e-5 * abs(exact), (mask, differences, exact)
            self.derivatives.append(dict(mask=mask, derivative=exact, absolute_errors=differences))
            vectors.append(x.detach().numpy())
            logits.append(float(z.detach()))
            gradients.append(gradient.numpy())
        return np.stack(vectors), np.array(logits), np.stack(gradients)

    def evaluate(self, mask):
        return abs(float(self.state(mask)['probability'][0]) - self.reference)

    def snapshot(self, iteration, center, fitted):
        self.output.mkdir(parents=True, exist_ok=True)
        path = self.output / f'round_{iteration}.npz'
        np.savez_compressed(path, X=fitted[0], Y=fitted[1], G=fitted[2])
        return dict(unique_native_replays=len(self.states), gradient_evaluations=self.gradients,
                    seconds=time.perf_counter() - self.started,
                    factors=str(path), factors_sha256=sha(path))

    def finish(self):
        masks = sorted(self.states)
        self.output.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(self.output / 'replayed_features.npz', masks=masks,
                            X=np.stack([self.feature(m) for m in masks]),
                            logits=[float(self.states[m]['logit'][0]) for m in masks])
        return dict(unique_native_replays=len(masks), gradient_evaluations=self.gradients,
                    max_native_cut_error=max(self.parity, default=0.),
                    finite_differences=self.derivatives,
                    seconds=time.perf_counter() - self.started)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--parent', type=Path, default=DEFAULT_PARENT)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--limit', type=int, default=None, help='Smoke only; full run uses all 18 cases.')
    args = parser.parse_args()
    parent, output = args.parent.resolve(), args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    sys.path.insert(0, str(parent))
    import features as f
    import native
    torch.set_num_threads(1)
    cases = read(parent / 'CASES.json')['cases']
    if args.limit is not None:
        cases = cases[:args.limit]
    paths = [HERE / n for n in ('run.py', 'search.py', 'PROTOCOL.md')]
    paths += [parent / 'features.py', parent / 'CASES.json', Path(native.__file__),
              f.PARENT / 'frozen_model.pth']
    paths += sorted((f.SOURCE / 'model').glob('*.py'))
    paths += sorted((f.SOURCE / 'modules').glob('*.py'))
    paths += sorted((f.SOURCE / 'utils').glob('*.py'))
    paths += [f.PARENT / 'data' / n for n in ('ml_wikipedia.csv', 'ml_wikipedia.npy', 'ml_wikipedia_node.npy')]
    paths += [parent / 'selections' / f"{c['id']}.json" for c in cases]
    paths += [f.PREVIOUS / 'native' / f"{c['id']}.json" for c in cases]
    manifest = dict(files={str(p): sha(p) for p in paths}, cases=cases,
                    python=sys.version, torch=torch.__version__, numpy=np.__version__,
                    parent=str(parent), rounds=4, keep=3, candidate_count=8,
                    branch='main', outcomes_used_only_after_selection=True)
    save(output / 'MANIFEST.json', manifest)
    all_rows, all_audits = [], []
    masks = choices(8, 3)
    started = time.perf_counter()
    for case in cases:
        attr = read(f.PREVIOUS / 'native' / f"{case['id']}.json")
        zref = float(attr['logit'])
        pref = float(torch.sigmoid(torch.tensor(zref, dtype=torch.float64)))
        original = read(parent / 'selections' / f"{case['id']}.json")['selections']
        context_bits = [(255 ^ m).bit_length() - 1 for m in case['fit_contexts'][1:]]
        host = f.Host(f.PARENT / 'frozen_model.pth', stop=case['stop'])
        results, audits = {}, {}
        for name, refresh in [('refit', True), ('frozen', False)]:
            replay = Replay(f, host, case, pref, output / str(case['id']) / name)
            rounds = iterate(8, 3, 4, context_bits, replay.feature, replay.fit,
                             replay.evaluate, zref, refresh=refresh, snapshot=replay.snapshot)
            first = rounds[0]
            old = original['pre_encoder--logit']
            np.testing.assert_allclose([first['scores'][m] for m in masks], old['scores'], rtol=1e-8, atol=1e-8)
            assert first['probes'] == old['probes'], (first['probes'], old['probes'])
            assert all(r['best_mask'].bit_count() == 3 for r in rounds)
            assert all(b['best_error'] <= a['best_error'] for a, b in zip(rounds, rounds[1:]))
            results[name] = rounds
            audits[name] = replay.finish()
        # Native contributions and the parent's selector are unchanged.
        lrp = original['native_lrp_restricted']
        baseline = Replay(f, host, case, pref, output / str(case['id']) / 'memexplainer')
        lrp_errors = {m: baseline.evaluate(m) for m in lrp['probes']}
        lrp_best = min(lrp_errors, key=lambda m: (lrp_errors[m], m))
        results['memexplainer'] = dict(initial=lrp['initial'], probes=lrp['probes'],
                                       errors=lrp_errors, best_mask=lrp_best)
        audits['memexplainer'] = baseline.finish()
        seal = output / str(case['id']) / 'SELECTIONS.json'
        save(seal, results)
        sealed_hash = sha(seal)
        # Exhaustive outcomes are first opened here, after all selectors finish.
        with np.load(parent / 'outcomes' / f"{case['id']}.npz") as table:
            errors = np.abs(table['probability'][:, 0] - pref)
            oracle = float(errors[masks].min())
            repeat_errors = []
            for mask in sorted({results[n][-1]['best_mask'] for n in ('refit', 'frozen')} | {lrp_best, lrp['initial']}):
                actual = f.native_state(host, case, mask)
                repeat_errors.append(abs(float(actual['logit'][0]) - float(table['logit'][mask, 0])))
            for name in ('refit', 'frozen'):
                for r in results[name]:
                    for mask, error in r['errors'].items():
                        assert abs(error - errors[mask]) < 1e-9
            for mask, error in lrp_errors.items():
                assert abs(error - errors[mask]) < 1e-9
            assert max(repeat_errors) < 1e-9
        assert sha(seal) == sealed_hash
        common = dict(case=case['id'], split=case['split'], stop=case['stop'], oracle=oracle,
                      full_history_logit=zref, full_history_probability=pref)
        def row(method, error, **extra):
            all_rows.append(dict(common, method=method, probability_error=float(error), **extra))
        for name in ('refit', 'frozen'):
            for r in results[name]:
                row(f"{name}_r{r['round']}", r['best_error'], mask=r['best_mask'],
                    search_replays=r['search_replays'], total_replays=r['unique_native_replays'],
                    gradient_evaluations=r['gradient_evaluations'], seconds=r['seconds'],
                    random_search_matched=expected_random(errors[masks], r['search_replays']),
                    random_total_matched=expected_random(errors[masks], r['unique_native_replays']))
        row('agop_initial', errors[original['pre_encoder--logit']['initial']], mask=original['pre_encoder--logit']['initial'])
        row('memexplainer', lrp_errors[lrp['initial']], mask=lrp['initial'])
        row('memexplainer_replay8', lrp_errors[lrp_best], mask=lrp_best)
        row('random8', expected_random(errors[masks], 8))
        row('oracle', oracle)
        all_audits.append(dict(case=case['id'], methods=audits, selections_sha256=sealed_hash,
                              independent_native_replay_max_error=max(repeat_errors),
                              original_round1_scores_and_proposals_match=True))
        save(output / 'RESULTS.json', all_rows)
        save(output / 'AUDIT.json', all_audits)
        print(json.dumps(dict(case=case['id'], split=case['split'],
                              old=results['refit'][0]['best_error'],
                              refit=results['refit'][-1]['best_error'],
                              frozen=results['frozen'][-1]['best_error'],
                              memexplainer=lrp_errors[lrp['initial']],
                              random8=expected_random(errors[masks], 8),
                              elapsed_seconds=time.perf_counter() - started)), flush=True)
        del host
    for path, digest in manifest['files'].items():
        assert sha(Path(path)) == digest, path
    save(output / 'COMPLETE.json', dict(cases=len(cases), pass_all_checks=True,
                                       seconds=time.perf_counter() - started,
                                       max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))


if __name__ == '__main__':
    main()

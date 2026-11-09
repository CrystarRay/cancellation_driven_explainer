"""Native KL acceptance with read-only reuse of previously replayed features."""
import time
import numpy as np
import torch
import native_protocol as p


def native_kl(helpers, reference_probability, selected_logit):
    probability = float(torch.sigmoid(torch.tensor(selected_logit, dtype=torch.float64)))
    return helpers['kl_divergence'](helpers['binary_prob_vector'](reference_probability),
                                    helpers['binary_prob_vector'](probability))


class CachedKLReplay(p.NativeReplay):
    def __init__(self, *args, previous, helpers):
        super().__init__(*args)
        self.helpers, self.cached, self.used = helpers, {}, set()
        self.cache_checks = []
        for name in ('refit', 'frozen'):
            with np.load(previous / name / 'replayed_features.npz') as data:
                for mask, x, z in zip(data['masks'], data['X'], data['logits']):
                    mask = int(mask)
                    if mask in self.cached:
                        np.testing.assert_allclose(x, self.cached[mask][0], atol=1e-12, rtol=0)
                        assert abs(float(z) - self.cached[mask][1]) < 1e-9
                    self.cached[mask] = (x.copy(), float(z))

    def state(self, mask):
        self.used.add(mask)
        fresh = mask not in self.states
        state = super().state(mask)
        if fresh and mask in self.cached:
            x = self.f.compact('pre_encoder', self.f.input_value(state, 'pre_encoder')).numpy()
            error = max(float(np.max(abs(x - self.cached[mask][0]))),
                        abs(float(state['logit'][0]) - self.cached[mask][1]))
            assert error < 1e-9
            self.cache_checks.append(error)
        return state

    def feature(self, mask):
        self.used.add(mask)
        if mask in self.cached and mask not in self.states:
            return self.cached[mask][0]
        return super().feature(mask)

    def logit(self, mask):
        self.used.add(mask)
        if mask in self.states:
            return float(self.states[mask]['logit'][0])
        if mask in self.cached:
            return self.cached[mask][1]
        return float(self.state(mask)['logit'][0])

    def evaluate(self, mask):
        return native_kl(self.helpers, self.reference, self.logit(mask))

    def snapshot(self, iteration, center, fitted):
        result = super().snapshot(iteration, center, fitted)
        result.update(unique_native_replays=len(self.used), physical_native_replays=len(self.states),
                      acceptance_metric='native_kl')
        return result

    def finish(self):
        masks = sorted(self.used)
        self.output.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(self.output / 'replayed_features.npz',
                            masks=np.array([str(m) for m in masks]),
                            X=np.stack([self.feature(m) for m in masks]),
                            logits=[self.logit(m) for m in masks])
        return dict(unique_native_replays=len(masks), physical_native_replays=len(self.states),
                    cached_replays=len(masks) - len(self.states), gradient_evaluations=self.gradients,
                    max_native_cut_error=max(self.parity, default=0.),
                    max_cache_check_error=max(self.cache_checks, default=0.),
                    cache_checks=len(self.cache_checks), finite_differences=self.derivatives,
                    seconds=time.perf_counter() - self.started)

"""Reversible message-amplitude gates on native TGAT's aggregation inputs."""
import numpy as np
import torch


def scale_inputs(args, event_ids, index, gates):
    """Scale node/edge/time parts of each historical token; preserve padding."""
    src, src_t, seq, seq_t, seq_e, mask = args
    if event_ids.shape != tuple(seq.shape[:2]):
        raise RuntimeError("Sampler/aggregation shapes do not align")
    if any(int(e) != 0 and int(e) not in index for e in event_ids.flat):
        raise RuntimeError("A sampled event is outside the locked candidate set")
    positions = np.array([index.get(int(e), len(index)) for e in event_ids.flat]).reshape(event_ids.shape)
    lookup = torch.cat((gates, gates.new_ones(1)))
    factors = lookup[torch.as_tensor(positions, device=gates.device)].unsqueeze(-1)
    return src, src_t, seq*factors, seq_t*factors, seq_e*factors, mask


class RecordingFinder:
    def __init__(self, original, stack):
        self.original, self.stack = original, stack

    def get_temporal_neighbor(self, *args, **kwargs):
        result = self.original.get_temporal_neighbor(*args, **kwargs)
        self.stack.append(result[1])
        return result


class MessageGates:
    """Shared event-ID gates, including all recursive sampled occurrences."""
    def __init__(self, frozen, target, events):
        self.frozen, self.model, self.target = frozen, frozen.model, target
        self.events = list(events)
        self.index = {e: i for i, e in enumerate(self.events)}
        self.stack, self.handles = [], []
        self.current = None
        self.forwards = self.backwards = 0
        self.occurrences = {}

    def __enter__(self):
        self.original_finder = self.model.ngh_finder
        self.model.ngh_finder = RecordingFinder(self.original_finder, self.stack)
        for module in self.model.attn_model_list:
            self.handles.append(module.register_forward_pre_hook(self._hook))
        return self

    def __exit__(self, *_):
        for handle in self.handles:
            handle.remove()
        self.model.ngh_finder = self.original_finder
        self.stack.clear()
        self.current = None

    def _hook(self, module, args):
        if not self.stack or self.current is None:
            raise RuntimeError("Unbalanced sampling stack or missing gate vector")
        ids = self.stack.pop()
        for event in ids.flat:
            if int(event):
                self.occurrences[int(event)] = self.occurrences.get(int(event), 0)+1
        return scale_inputs(args, ids, self.index, self.current)

    def logit(self, gates):
        if tuple(gates.shape) != (len(self.events),) or self.stack:
            raise RuntimeError("Invalid gates or unconsumed sampler state")
        self.current = gates
        self.occurrences = {}
        self.forwards += 1
        try:
            t = self.target
            value = self.model.get_prob(np.array([t.source]), np.array([t.destination]),
                                        np.array([t.timestamp]), logit=True)[0]
            if self.stack:
                raise RuntimeError("Unconsumed sampled events after native prediction")
            return value
        finally:
            self.current = None

    def value(self, gates):
        with torch.no_grad():
            return float(self.logit(torch.as_tensor(gates, dtype=torch.float32, device=self.frozen.device)).cpu())

    def gradient(self, gates):
        x = torch.tensor(gates, dtype=torch.float32, device=self.frozen.device, requires_grad=True)
        value = self.logit(x)
        gradient = torch.autograd.grad(value, x)[0]
        self.backwards += 1
        return float(value.detach().cpu()), gradient.detach().cpu().numpy().astype(float)


def attention_scores(records, events):
    """Mean over heads, sum over all recorded occurrences and layers."""
    index = {e: i for i, e in enumerate(events)}
    scores = np.zeros(len(events))
    for record in records:
        ids = record["src_ngh_eidx"].detach().cpu().numpy()
        weights = record["attn_weight"].detach().cpu().numpy().mean(axis=0)
        for event, weight in zip(ids.flat, weights.flat):
            if int(event) in index:
                scores[index[int(event)]] += float(weight)
    return scores

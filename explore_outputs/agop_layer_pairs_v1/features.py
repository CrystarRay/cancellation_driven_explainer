"""Native tensor cuts; no event gates and no change to native parameters."""
from pathlib import Path
import sys
import numpy as np
import torch

ANCHOR = Path('/home/chenruizhang/.paseo/worktrees/1i2uat4y/old-camel')
PARENT = ANCHOR/'explore_outputs/agop_mem_native_v1'
PREVIOUS = ANCHOR/'explore_outputs/agop_geometry_explainer_v1'
sys.path.insert(0, str(PARENT))
from native import Host, SOURCE

OUTPUTS = {
    'pending_message': ['updated_memory', 'embedding', 'prelogit', 'logit', 'probability'],
    'pre_update_memory': ['updated_memory', 'embedding', 'prelogit', 'logit', 'probability'],
    'query_memory': ['embedding', 'prelogit', 'logit', 'probability'],
    'pre_encoder': ['neighbor_sum', 'embedding', 'prelogit', 'logit', 'probability'],
    'encoder_fusion': ['embedding', 'prelogit', 'logit', 'probability'],
    'embedding': ['preactivation', 'prelogit', 'logit', 'probability'],
    'preactivation': ['prelogit', 'logit', 'probability'],
    'prelogit': ['logit', 'probability'],
}
PARTIAL = {'pending_message', 'pre_update_memory', 'query_memory'}
OUT_KEYS = ['updated_memory', 'neighbor_sum', 'embedding', 'preactivation', 'prelogit', 'logit', 'probability']


def tensor(value):
    return torch.as_tensor(value, dtype=torch.float64)


def capture(host, case, memory, node_ids):
    em = host.model.embedding_module; head = host.model.affinity_score
    seen = {}
    def pre_neighbor(module, inputs):
        seen['nf'] = inputs[0][:2].detach().clone()
    def pre_fusion(module, inputs):
        seen['fusion'] = inputs[0][:2].detach().clone()
    def pre_head(module, inputs):
        seen['embedding'] = torch.cat(inputs, dim=-1).detach().reshape(-1).clone()
    def preactivation(module, inputs, result):
        seen['preactivation'] = result.detach().reshape(-1).clone()
    def prelogit(module, inputs, result):
        seen['prelogit'] = result.detach().reshape(-1).clone()
    hooks = [em.linear_1[0].register_forward_pre_hook(pre_neighbor),
             em.linear_2[0].register_forward_pre_hook(pre_fusion),
             head.register_forward_pre_hook(pre_head), head.fc1.register_forward_hook(preactivation),
             head.act.register_forward_hook(prelogit)]
    try:
        z = host.logit(case, memory).detach().reshape(1)
    finally:
        for hook in hooks:
            hook.remove()
    seen['root'] = seen['fusion'][:, 172:].clone()
    seen['neighbor_sum'] = seen['fusion'][:, :172].reshape(-1).clone()
    seen['logit'] = z; seen['probability'] = z.sigmoid()
    seen['updated_memory'] = memory[[case['source'], case['destination']]].detach().reshape(-1).clone()
    seen['memory'] = memory[node_ids].detach().clone()
    return seen


def native_state(host, case, mask):
    events = [e for i, e in enumerate(case['events']) if mask & (1 << i)]
    ids = case['nodes']; lookup = {n: i for i, n in enumerate(ids)}
    with torch.no_grad():
        memory = host.replay_selected(events, native=True)
        with host.selected_neighbors(events):
            result = capture(host, case, memory, ids)
            n, e, t = host.model.embedding_module.neighbor_finder.get_temporal_neighbor(
                np.array([case['source'], case['destination']]), np.full(2, case['timestamp']), n_neighbors=10)
        result['neighbor_indices'] = torch.tensor([[lookup[int(v)] for v in row] for row in n], dtype=torch.long)
        result['edge_ids'] = torch.tensor(e, dtype=torch.long)
        result['root_indices'] = torch.tensor([lookup[case['source']], lookup[case['destination']]], dtype=torch.long)
        result['node_features'] = host.model.node_raw_features[ids].detach().clone()
        result['old_memory'] = host.model.memory.memory[ids].detach().clone()
        result['messages'] = torch.zeros((len(ids), 688), dtype=torch.float64)
        result['active'] = torch.zeros(len(ids), dtype=torch.bool)
        for i, node in enumerate(ids):
            pending = host.model.memory.messages.get(node, [])
            if pending:
                result['messages'][i] = pending[-1][0].detach()
                result['active'][i] = True
    return result


def input_value(state, cut):
    roots = state['root_indices']
    if cut == 'pending_message':
        return state['messages'][roots].reshape(-1)
    if cut == 'pre_update_memory':
        return state['old_memory'][roots].reshape(-1)
    if cut == 'query_memory':
        return state['memory'].reshape(-1)
    if cut == 'pre_encoder':
        return torch.cat([state['root'].reshape(-1), state['nf'].reshape(-1)])
    if cut == 'encoder_fusion':
        return state['fusion'].reshape(-1)
    return state[cut].reshape(-1)


def compact(cut, raw):
    if cut != 'pre_encoder':
        return raw
    return torch.cat([raw[:688], raw[688:].reshape(2, 10, 516).sum(dim=1).reshape(-1)/np.sqrt(10)])


def expand(cut, value, template):
    if cut != 'pre_encoder':
        return value
    old = compact(cut, template)
    correction = ((value[688:]-old[688:])/np.sqrt(10)).reshape(2, 1, 516)
    neighbors = template[688:].reshape(2, 10, 516)+correction
    return torch.cat([value[:688], neighbors.reshape(-1)])


def lift_direction(cut, vector):
    if cut != 'pre_encoder':
        return vector
    return np.concatenate([vector[:688], np.repeat(vector[688:].reshape(2, 1, 516)/np.sqrt(10), 10, axis=1).reshape(-1)])


def physical_diagonal(cut, diagonal):
    if cut != 'pre_encoder':
        return diagonal
    return np.concatenate([diagonal[:688], np.repeat(diagonal[688:].reshape(2, 1, 516)/10, 10, axis=1).reshape(-1)])


def selected_coordinate_energy(cut, jac, coordinates):
    if cut != 'pre_encoder':
        return float(np.sum(jac[:, coordinates]**2))
    result = 0.
    for index in coordinates:
        if index < 688:
            result += float(np.sum(jac[:, index]**2))
        else:
            row = (index-688)//(10*516); feature = (index-688) % 516
            result += float(np.sum(jac[:, 688+row*516+feature]**2))/10
    return result


def forward(host, cut, value, side):
    """Ordinary differentiable forward from an actual internal tensor boundary."""
    m = host.model; em = m.embedding_module; head = m.affinity_score
    roots = side['root_indices']; result = {}
    if cut in PARTIAL:
        if cut == 'query_memory':
            memory = value.reshape_as(side['memory'])
        else:
            old, messages = side['old_memory'], side['messages']
            if cut == 'pending_message':
                messages = messages.index_copy(0, roots, value.reshape(2, 688))
            else:
                old = old.index_copy(0, roots, value.reshape(2, 172))
            updated = m.memory_updater.memory_updater(messages, old)
            memory = torch.where(side['active'][:, None], updated, old)
        result['updated_memory'] = memory[roots].reshape(-1)
        root = torch.cat([memory[roots]+side['node_features'][roots], side['root'][:, 172:]], dim=1)
        ni = side['neighbor_indices']
        nf = torch.cat([memory[ni]+side['node_features'][ni], side['nf'][:, :, 172:]], dim=2)
    elif cut == 'pre_encoder':
        root = value[:688].reshape(2, 344)
        nf = value[688:].reshape(2, 10, 516)
    if cut in PARTIAL or cut == 'pre_encoder':
        cache = em._graph_sum_forward(1, root[:, :172], root[:, 172:].unsqueeze(1),
                                     nf[:, :, :172], nf[:, :, 172:344], nf[:, :, 344:])
        fusion, emb = cache.z, cache.source_embedding
        result['neighbor_sum'] = cache.neighbors_sum.reshape(-1)
        result['fusion'] = fusion.reshape(-1)
    elif cut == 'encoder_fusion':
        fusion = value.reshape(2, 516)
        emb = em.linear_2[0](fusion)
    elif cut == 'embedding':
        emb = value.reshape(2, 172)
    if cut not in {'preactivation', 'prelogit'}:
        result['embedding'] = emb.reshape(-1)
        pre = head.fc1(emb.reshape(1, -1)).reshape(-1)
    elif cut == 'preactivation':
        pre = value
    if cut != 'prelogit':
        result['preactivation'] = pre
        h = head.act(pre)
    else:
        h = value
    result['prelogit'] = h
    result['logit'] = head.fc2(h).reshape(-1)
    result['probability'] = result['logit'].sigmoid()
    return result


def compact_forward(host, cut, value, side):
    return forward(host, cut, expand(cut, value, input_value(side, cut)), side)


def jacobians(host, cut, value, side):
    names = OUTPUTS[cut]
    def func(x):
        outputs = compact_forward(host, cut, x, side)
        return tuple(outputs[n] for n in names)
    values = func(value)
    derivatives = torch.autograd.functional.jacobian(func, value, vectorize=True)
    return {n: v.detach().numpy() for n, v in zip(names, values)}, {n: j.detach().numpy() for n, j in zip(names, derivatives)}


def serialize_state(state):
    return {k: v.detach().numpy() for k, v in state.items()}


def deserialize_state(arrays):
    return {k: torch.from_numpy(v.copy()) for k, v in arrays.items()}

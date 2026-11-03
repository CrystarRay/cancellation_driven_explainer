"""Post-run step-size diagnosis; never changes the frozen pass/fail criteria."""
import csv
import numpy as np
import torch
from bridge import HERE, Pilot, read, write

result = read(HERE / 'RESULTS.json')
bad = {r['query'] for r in result['finite_difference_failures']}
cases = [c for c in read(HERE / 'PROTOCOL.json')['cases'] if c['id'] in bad]
pilot = Pilot()
state = pilot.state()
memory, last = state
scale = float(torch.linalg.vector_norm(memory[pilot.rows])) / np.sqrt(len(pilot.rows))
checks = []
for case in cases:
    x = np.load(HERE / 'fit' / (case['id'] + '.npz'))
    g = x['gradients'][0]
    coordinate = np.zeros_like(g); coordinate[np.argmax(np.abs(g))] = 1.
    for name, v in [('gradient', g / np.linalg.norm(g)), ('maximum_coordinate', coordinate)]:
        points = []
        for fraction in (.003, .001, .0003, .0001, .00003, .00001):
            epsilon = scale * fraction
            delta = torch.from_numpy((epsilon * v).reshape(len(pilot.rows), 172)).to(memory.dtype)
            outputs = []
            for sign in (1., -1.):
                altered = memory.index_copy(0, torch.as_tensor(pilot.rows), memory[pilot.rows] + sign * delta)
                outputs.append(float(pilot.value(case, (altered, last))))
            points.append({'fraction': fraction, 'derivative': float((outputs[0] - outputs[1]) / (2 * epsilon))})
        checks.append({'query': case['id'], 'direction': name, 'gradient_prediction': float(g @ v), 'steps': points})
with (HERE / 'full_table.csv').open() as f:
    rows = list(csv.DictReader(f))
qualified = []
for method in sorted({r['method'] for r in rows}):
    for budget in (2, 4, 6):
        subset = [r for r in rows if r['method'] == method and int(r['retained']) == budget and r['query'] not in bad]
        qualified.append({'method': method, 'retained': budget, 'queries': len(subset),
            **{key: float(np.mean([float(r[key]) for r in subset])) for key in
               ('probability_difference', 'kl', 'absolute_logit_change')}})
write(HERE / 'NUMERICAL_FOLLOWUP.json', {'type': 'post-hoc diagnostic; primary 20-query results unchanged',
      'failed_queries': sorted(bad), 'step_sweep': checks, 'qualified_query_sensitivity_table': qualified})
print({'failed_queries': sorted(bad), 'step_sweep': checks,
       'qualified_primary': [r for r in qualified if r['retained'] == 4]})

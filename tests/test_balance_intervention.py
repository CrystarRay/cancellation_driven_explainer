from unittest.mock import patch

import numpy as np

from test_exact_cancellation import _setup
from sampling_cliff import balance_intervention as bi
from sampling_cliff import exact_cancellation as exact
from sampling_cliff.gate_clock import capture_gate


def test_structural_balance_changes_preserve_count_and_require_threshold_crossing():
    options = [[{'side': s, 'out': 10+s, 'in': 20+s, 'rank': 1, 'change': d}
                for d in (-1, 0, 1)] for s in (0, 1)]
    t, c, nt, nc = bi.candidate_pairs(options, [4, 0])
    assert nt == nc == 1 and len(t) == len(c) == 1
    assert [p['change'] for p in t[0]] == [-1, 1]
    assert [p['change'] for p in c[0]] == [0, 0]
    assert bi.score([3, 1]) == .5
    # Four total packets at [2,2] cannot cross .5 with a single transfer.
    assert bi.candidate_pairs(options, [2, 2])[2] == 0


def test_calipers_reject_a_single_large_confounded_quantity_and_keep_deterministic_best():
    swaps = [{'side': s, 'out': 10+s, 'in': 20+s, 'rank': 1} for s in (0, 1)]
    t = [{'descriptors': [1., 1., 1., 1., 1.], 'swaps': swaps}]
    c = [{'descriptors': [1., 1., 1., 1., 1.1], 'swaps': swaps}]
    assert bi.choose_pair(t, c)[0] is None
    c.append({'descriptors': [1., 1., 1., 1., 1.01], 'swaps': swaps})
    selection, minimum = bi.choose_pair(t, c)
    assert selection['control_index'] == 1 and minimum < .02


def test_two_endpoint_descriptor_composition_equals_actual_joint_native_sampling():
    frozen, probe, events, windows, panel = _setup()
    plan = exact.plan_case(frozen, events, probe, windows, panel)
    old = capture_gate(frozen, probe, windows[0], probe.crossing_outside_time)
    incoming = bi.pools(frozen, probe, windows[0])
    swaps, parts = [], []
    for side in (0, 1):
        outgoing = next(int(e) for e in windows[0][side] if e and e != 35)
        row = incoming[side][0]
        swap = {'side': side, 'out': outgoing, 'in': row['id'], 'rank': row['rank']}
        changed = bi.changed_windows(probe, windows[0], [swap], frozen)
        native = capture_gate(frozen, probe, changed, probe.crossing_outside_time)
        parts.append(bi.side_summary(frozen, old, native, side, swap, plan))
        swaps.append(swap)
    joint_windows = bi.changed_windows(probe, windows[0], swaps, frozen)
    native = capture_gate(frozen, probe, joint_windows, probe.crossing_outside_time)
    joint = [bi.side_summary(frozen, old, native, side, swaps[side], plan) for side in (0, 1)]
    for event in panel:
        a, b = bi.assemble(parts, event, swaps), bi.assemble(joint, event, swaps)
        np.testing.assert_allclose(a['descriptors'], b['descriptors'], atol=1e-7, rtol=0)
        assert a['counts'] == b['counts']


def test_preparation_protects_focal_and_event_without_full_masked_query_access():
    frozen, probe, events, windows, panel = _setup()
    original = exact.route_score
    def guard(frozen, baseline, deleted=None, *args, **kwargs):
        assert deleted is None
        return original(frozen, baseline, deleted, *args, **kwargs)
    with patch.object(exact, 'route_score', guard), patch.object(bi, 'measure', side_effect=AssertionError('Outcome during planning')):
        plan = exact.plan_case(frozen, events, probe, windows, panel)
        result = bi.prepare_case(frozen, plan)
    for event, row in result['events'].items():
        for arm in ('treatments', 'controls'):
            for candidate in row[arm]:
                for swap in candidate['swaps']:
                    assert swap['in'] != int(event) and swap['out'] != int(event)
                    assert row['focal_name'] != f"{swap['side']}/event:{swap['out']}"


def test_full_effect_and_affine_readout_reconstruction_on_native_fixture():
    frozen, probe, events, windows, panel = _setup()
    plan = exact.plan_case(frozen, events, probe, windows, panel)
    output = bi.measure(frozen, probe, windows[0], 35, plan['events']['35']['focal_name'])
    assert max(output['errors'].values()) < 1e-5
    w, d = np.asarray(output['affine']['weights']), np.asarray(output['affine']['deltas'])
    np.testing.assert_allclose(np.sum(w*d, axis=1), output['affine']['packet_effects'], atol=1e-12)

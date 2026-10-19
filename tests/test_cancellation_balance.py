from unittest.mock import patch

from sampling_cliff.cancellation_balance import add_features, balance, prior_ids
from sampling_cliff import exact_cancellation as exact
from test_exact_cancellation import _setup


def test_balance_is_endpoint_symmetric_and_counts_physical_packets_once():
    paths = [{'name': str(i), 'group': g} for i, g in enumerate([0, 1, 3, 3])]
    assert balance(paths) == {'endpoint_counts': [2, 2], 'score': 1.}
    assert balance([{'name': str(i), 'group': 1} for i in range(4)])['score'] == 0
    assert balance(paths[:3])['score'] == 2 / 3
    assert balance([])['score'] == 0
    flipped = [{**p, 'group': (p['group'] + 2) % 4} for p in paths]
    assert balance(flipped)['score'] == balance(paths)['score']
    try:
        balance(paths + paths)
    except ValueError:
        pass
    else:
        raise AssertionError('Duplicate physical packet accepted')


def test_balance_preparation_never_reads_full_deletion_or_route_outcomes():
    frozen, probe, events, windows, panel = _setup()
    original = exact.route_score
    def guarded(frozen, baseline, deleted=None, *args, **kwargs):
        assert deleted is None
        return original(frozen, baseline, deleted, *args, **kwargs)
    with patch.object(exact, 'route_score', guarded):
        planned = add_features(exact.plan_case(frozen, events, probe, windows, panel))
    row = planned['events']['35']
    assert row['balance']['endpoint_counts'] == [1, 1]
    assert row['balance']['score'] == 1 and row['balance']['group'] == 'high'
    # Deletion budgets and surrounding event sets do not enter this one score.
    bare = [{'name': p['name'], 'group': p['group']} for p in row['paths']]
    assert balance(bare)['score'] == row['balance']['score']


def test_prior_inventory_handles_outcome_only_targets_and_nested_probe_metadata():
    from pathlib import Path
    from tempfile import TemporaryDirectory
    import json
    with TemporaryDirectory() as folder:
        path = Path(folder) / 'prior.json'
        path.write_text(json.dumps({'excluded_contexts': [5], 'excluded_targets': [6],
            'selected': [{'target_event_id': 10, 'context_node': 11}],
            'cases': [{'target_event_id': 12},
                      {'probe': {'context_node': 13, 'target': {'event_id': 14}}}]}))
        assert prior_ids([path]) == ({5, 11, 13}, {6, 10, 12, 14})

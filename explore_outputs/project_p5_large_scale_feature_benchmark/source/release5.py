"""Check the native evidence and produce a content-addressed P5 release."""
import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from base5 import DS, K, WIDTH, OUT, P4, c, read, save, state
from case5 import explain


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_evidence():
    cases = pd.read_csv(OUT / 'tables/all_measurements.csv')
    core = cases[cases.phase == 'test'].copy()
    keys = ['dataset', 'query', 'seed', 'd', 'k']
    main = core[core.method == 'P4']
    assert len(main) == len(main.drop_duplicates(keys)) == 1920
    assert main.worlds.max() <= 19 and main.back.eq(1).all()
    assert main.verify_worlds.eq(22).all() and set(main.d) == set(WIDTH) and set(main.k) == set(K)
    assert main.groupby(['dataset', 'seed', 'd', 'k'])['query'].nunique().eq(24).all()
    assert set(zip(main.dataset, main.seed)) == {('wiki', 11), ('wiki', 29), ('wiki', 47), ('reddit', 0)}
    assert core.groupby('method').size().eq(len(main)).all()
    assert len(set(cases.loc[cases.phase == 'cost', 'folder'])) == 20
    lock = read('locks/test.json')
    for name, expected in lock['source'].items():
        assert digest(OUT / 'source' / name) == expected, name
    for name, path in [('cohorts', 'QUERY_COHORTS.json'), ('pools', 'CANDIDATE_POOL_MANIFEST.json'), ('references', 'REFERENCE_MANIFEST.json')]:
        assert digest(OUT / path) == lock[name], name
    for name, expected in c.read('locks/freeze.json')['source'].items():
        assert digest(P4 / 'source' / name) == expected, name
    for _, row in main.drop_duplicates(['dataset', 'seed']).iterrows():
        ex = explain(row.dataset, int(row['query']), int(row.seed), int(row.d), int(row.k))
        assert len({(a['event_id'], a['feature_index']) for a in ex['selected_features']}) == row.k
        assert all(np.isfinite(a['signed_attribution']) and a['timestamp'] < ex['timestamp'] for a in ex['selected_features'])
        assert len(ex['keep_logits']) == len(ex['remove_logits']) == 11
    links = pd.DataFrame(read('QUERY_COHORTS.json'))
    assert len(links) == 56 and len(links.drop_duplicates(['dataset', 'source', 'destination'])) == 56
    strict = pd.read_csv(OUT / 'tables/strict_audit.csv')
    assert len(strict) == 240 and strict.nearest_previous.gt(0).all()
    for ds in DS:
        assert links[(links.dataset == ds) & (links.split == 'test')]['query'].nunique() == 24
    figs = sorted((OUT / 'figures').glob('*.png'))
    assert len(figs) == 20
    for path in figs:
        with Image.open(path) as image:
            image.verify()
    return core, keys


def check_links():
    for md in OUT.glob('*.md'):
        for ref in re.findall(r'\]\(([^)\s]+)\)', md.read_text()):
            if '://' not in ref and not ref.startswith('#'):
                assert (OUT / ref.split('#')[0]).exists(), (md.name, ref)


def core_frontier(core, keys):
    marked = []
    for _, case in core.groupby(keys):
        values = case[['panel', 'unseen', 'end_s']].to_numpy()
        flags = [not ((values <= v).all(axis=1) & (values < v).any(axis=1)).any() for v in values]
        marked.append(case[keys + ['method', 'panel', 'unseen', 'end_s', 'worlds', 'back']].assign(nondominated=flags))
    frontier = pd.concat(marked, ignore_index=True)
    frontier.to_csv(OUT / 'tables/core_frontier.csv', index=False)
    summary = frontier.groupby(['dataset', 'd', 'method']).nondominated.agg(['sum', 'size', 'mean'])
    summary.to_csv(OUT / 'tables/core_frontier_counts.csv')


def main(check):
    if check:
        manifest = read('locks/delivered_files.json')
        for rel, expected in manifest.items():
            assert digest(OUT / rel) == expected, rel
        check_evidence()
        check_links()
        print(f'Verified {len(manifest)} released files and all four checkpoint cohorts.')
        return
    core, keys = check_evidence()
    core_frontier(core, keys)
    state('G3', 'All six benchmark branches and independent native confirmation finished. Large-width P4 had higher panel error than P2 on both datasets. Released 20 measured figures, per-case native traces, paired inference and reproducibility checks.')
    files = sorted(p for p in OUT.rglob('*') if p.is_file() and not set(p.relative_to(OUT).parts) & {'logs', '__pycache__'} and p.name != 'delivered_files.json')
    save('locks/delivered_files.json', {str(p.relative_to(OUT)): digest(p) for p in files})
    check_links()
    print(f'Released {len(files)} files. Full-cohort frontier covers {len(core)} selections.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--check', action='store_true', help='Read-only release verification')
    main(parser.parse_args().check)

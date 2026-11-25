"""Check frozen inputs, replay caches, seals and measured H0 outputs without inference."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def check_hash(path, expected):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    if digest.hexdigest() != expected:
        raise ValueError(f'Hash mismatch: {path}')


def verify():
    release = json.loads((ROOT / 'locks/release.json').read_text())
    for name, value in release['hashes'].items():
        check_hash(ROOT / name, value)
    for entry in json.loads((ROOT / 'CHECKPOINT_MANIFEST.json').read_text()):
        check_hash(Path(entry['path']), entry['sha256'])

    calls = 0
    max_forward_error = 0.
    for split, seeds in [('dev', [11]), ('test', release['seeds'])]:
        native = {}
        for seed in seeds:
            directory = ROOT / 'contexts' / f'seed{seed}'
            with (directory / f'{split}_cache.csv').open() as stream:
                for row in csv.DictReader(stream):
                    query = int(row['query'])
                    check_hash(directory / f'q{query}.npz', row['file_sha256'])
                    native[seed, query] = float(row['native_logit'])
        seals = json.loads((ROOT / 'locks' / f'{split}_selections.json').read_text())
        if split == 'test':
            assert len(seals) == len(release['games']) * len(seeds)
        for name, digest in seals.items():
            path = ROOT / name
            check_hash(path, digest)
            seal = json.loads(path.read_text())
            for key, file in [('scores', 'scores.npz'), ('rankings', 'rankings.json')]:
                check_hash(path.parent / file, seal[key])
            with np.load(path.parent / 'effects.npz') as values:
                error = abs(float(values['original']) - native[seal['seed'], seal['query']])
                max_forward_error = max(max_forward_error, error)
                assert error < 1e-8
                assert len(values['singleton']) == 172 * len(seal['events'])
            calls += 1
    print(f'Verified {calls} dev and confirmation games; max factual logit error {max_forward_error:.6g}.')


if __name__ == '__main__':
    verify()

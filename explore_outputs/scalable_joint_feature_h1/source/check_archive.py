"""Verify H1's registered inputs, immutable predictor files and numerical release."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
def verify_hash(path, expected):
    sha=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):
            sha.update(chunk)
    if sha.hexdigest()!=expected:
        raise ValueError(f'Hash mismatch: {path}')
def main():
    release=json.loads((ROOT/'locks/release.json').read_text())
    assert release['new_method'] is False
    for name,value in release['hashes'].items():verify_hash(ROOT/name,value)
    for r in json.loads((ROOT/'CHECKPOINT_MANIFEST.json').read_text()):
        verify_hash(Path(r['path']),r['sha256'])
        cache=ROOT/'contexts'/f"seed{r['seed']}"
        meta=json.loads((cache/'prepare.json').read_text())
        assert meta['checkpoint']['sha256']==r['sha256'] and r['step']==1985
        verify_hash(cache/'states.npy',meta['sha256'])
    for split in ['dev','test']:
        sealed=json.loads((ROOT/'locks'/f'{split}_seals.json').read_text())
        groups=0
        for name,h in sealed.items():
            path=ROOT/name;verify_hash(path,h)
            for f,v in json.loads(path.read_text())['hashes'].items():verify_hash(path.parent/f,v)
            with np.load(path.parent/'exact.npz') as z:
                assert np.array_equal(z['effects'],z['factual']-z['logits'])
                assert np.max(abs(z['serial_logits']-z['logits']))<1e-8
                groups+=len(z['effects'])
        table=pd.read_csv(ROOT/'tables'/f'{split}_groups.csv')
        assert groups==len(table)
        print(f'{split}: {len(sealed)} sealed panels, {groups} requests, {table.novel.sum()} unqueried at attribution time.')
if __name__=='__main__':main()

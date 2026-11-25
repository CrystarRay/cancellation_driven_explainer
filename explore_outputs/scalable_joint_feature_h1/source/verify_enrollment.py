"""Reconstruct lock contents from raw features, registry and cohort before scoring."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT.parent


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def run():
    query_lock = json.loads((ROOT/'locks/query_census.json').read_text())
    queries = pd.read_csv(ROOT/'tables/queries.csv')
    donors = pd.read_csv(ROOT/'tables/donors.csv')
    assert sha(ROOT/'tables/queries.csv') == query_lock['query_sha256']
    for path, expected in json.loads((ROOT/'locks/donors.json').read_text()).items():
        assert sha(ROOT/path) == expected, path
    keys=set(queries.loc[queries.split=='test','query'])
    enrolled=set(donors.event)
    assert len(enrolled)==len(donors) and keys.isdisjoint(enrolled)
    fresh_pairs=set(zip(queries[queries.split=='test'].source,queries[queries.split=='test'].destination))
    for entry in query_lock['registry']:
        file=EXP/entry['path']
        assert sha(file)==entry['sha256'], file
        archive=pd.read_csv(file)
        if 'dataset' in archive:
            archive=archive[archive.dataset.str.lower().eq('wikipedia')]
        for col in {'query','edge','event','event_id','raw_event','source_message','destination_message','update_edge','anchor_edge'}.intersection(archive.columns):
            old_ids=set(pd.to_numeric(archive[col],errors='coerce').dropna().astype(int))
            assert not (enrolled|keys)&old_ids,(file,col,(enrolled|keys)&old_ids)
        if {'source','destination'}.issubset(archive):
            assert not fresh_pairs.intersection(zip(archive.source,archive.destination)), file
    panels=json.loads((ROOT/'locks/panels.json').read_text())
    rows=[]
    for p in panels:
        assert len(set(p['events']))==2
        assert len(p['columns'])==len(set(p['columns']))==16
        cells=p['columns']
        assert all(i//172 == k//8 for k,i in enumerate(cells))
        m=[g['mask'] for g in p['groups']]
        assert len(m)==len(set(m))
        for grp in p['groups']:
            mask=grp['mask']; assert mask.bit_count()==grp['size'] and 0<mask<(1<<16)
            scope='first' if mask<=255 else 'second' if not (mask&255) else 'cross'
            assert grp['scope']==scope
        kcount={k:sum(g['size']==k for g in p['groups']) for k in (2,4,8)}
        rows.append(dict(query=p['query'],split=p['split'],panel=p['panel'],first=p['events'][0],second=p['events'][1],
                         distinct_candidates=len(cells),requests=len(m),pairs=kcount[2],fours=kcount[4],eights=kcount[8]))
    pd.DataFrame(rows).to_csv(ROOT/'audit/enrollment_reproduced.csv',index=False)
    print(f'{len(queries)} queries, {len(enrolled)} distinct evaluated donor IDs, {len(query_lock["registry"])} exclusion manifests and {len(rows)} two-event panels checked.')


if __name__=='__main__':run()

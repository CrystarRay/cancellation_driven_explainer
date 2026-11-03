import json
import numpy as np
import pandas as pd
from core import HERE,PARENT,GEOMETRY,SOURCE,SEED,STOPS,write,sha,structural_candidates

events=pd.read_csv(PARENT/'data/ml_wikipedia.csv')
old={c['source'] for c in json.loads((PARENT/'CASES.json').read_text())['cases']}
old|={c['anchor'] for c in json.loads((GEOMETRY/'CASES.json').read_text())['cases']}
old|={8802,4086,41,9169,8348}
rng=np.random.default_rng(SEED);used=set(old);groups=[];candidates={}
for stop in STOPS:
    cases=[]
    for row in rng.permutation(np.arange(stop,stop+500)):
        r=events.iloc[row]
        if int(r.u) in used:continue
        used.add(int(r.u))
        cases.append({'id':str(int(r['idx'])),'event':int(r['idx']),'source':int(r.u),
                      'destination':int(r.i),'timestamp':float(r.ts),'stop':stop})
        if len(cases)==20:break
    assert len(cases)==20
    assert events.iloc[stop-1].ts<min(c['timestamp'] for c in cases)
    groups.append({'stop':stop,'cases':cases})
    candidates.update(structural_candidates(events,cases,stop))
write(HERE/'CASES.json',{'seed':SEED,'groups':groups,'excluded_sources':sorted(old),
                        'all_sources_distinct':True})
write(HERE/'CANDIDATES.json',{'cases':candidates,'construction':'history-only topology and update dependency structure'})
prior=json.loads((PARENT/'SOURCE_LOCK.json').read_text())
files={str(SOURCE/name):digest for name,digest in prior['files'].items()}
paths=list(HERE.glob('*.md'))+list(HERE.glob('*.py'))+[HERE/'CASES.json',HERE/'CANDIDATES.json',
      PARENT/'frozen_model.pth',PARENT/'native.py',PARENT/'selection.py',PARENT/'MANIFEST.json',
      GEOMETRY/'MANIFEST.json',GEOMETRY/'REPORT.md']+list((PARENT/'data').glob('*'))
for path in paths:
    if path.is_file():files[str(path)]=sha(path)
for path,digest in files.items():assert sha(path)==digest,path
write(HERE/'SOURCE_LOCK.json',{'files':files})
for dirname in ['native','states','fits','geometry','selections']:(HERE/dirname).mkdir(exist_ok=True)
print('Locked60 new cases; candidate counts:',[len(candidates[c['id']]) for g in groups for c in g['cases']])

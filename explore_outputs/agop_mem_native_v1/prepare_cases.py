import numpy as np
import pandas as pd
from native import HERE, write, sha

events = pd.read_csv(HERE/'data/ml_wikipedia.csv')
rng = np.random.default_rng(20261101)
excluded = {8802,4086,41,9169,8348}
cases=[]
used=set()
for row in rng.permutation(np.arange(138000,138500)):
    r=events.iloc[row]
    if int(r.u) in excluded or int(r.i) in excluded or int(r.u) in used:
        continue
    used.add(int(r.u))
    cases.append({'id':str(int(r['idx'])),'event':int(r['idx']),
                  'source':int(r.u),'destination':int(r.i),'timestamp':float(r.ts)})
    if len(cases)==20: break
assert len(cases)==20
test_time=float(np.quantile(events.ts,.85))
assert min(c['timestamp'] for c in cases)>test_time
assert events.iloc[137999].ts<min(c['timestamp'] for c in cases)
write(HERE/'CASES.json',{'seed':20261101,'stop':138000,'trace_start':136000,
    'test_boundary':test_time,'cases':cases,'excluded_prior_anchors':sorted(excluded),
    'protocol_sha256':sha(HERE/'PROTOCOL.md')})
print('Locked',len(cases),'new test queries with',len(used),'distinct source nodes')

from pathlib import Path
import json,sys,time,hashlib
from functools import lru_cache
import numpy as np
import pandas as pd
import torch
ROOT=Path(__file__).resolve().parents[1]
S4=ROOT.parent/'agop_historical_explainer_s4';sys.path.insert(0,str(S4/'source'))
import methods as s4
from bench import baseline
from s4_common import native,H1,S3,F1
def write(p,data):
    (ROOT/p).write_text(json.dumps(data,indent=2,default=lambda v:v.item() if isinstance(v,np.generic) else str(v),allow_nan=False)+'\n')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
@lru_cache(None)
def registry():return pd.read_csv(ROOT/'tables/queries.csv').set_index('query')
native.queries=registry
def panel(q):
    t=pd.read_csv(ROOT/'tables/donors.csv');t=t[t['query']==q]
    return tuple(t.event.astype(int)),np.concatenate([i*172+np.array(json.loads(c)) for i,c in enumerate(t.coordinates)])
def context(q,s):
    ev,cols=panel(q);return native.get_context(int(s),int(q),ev),cols
BUDGETS=(4,8,16,32)

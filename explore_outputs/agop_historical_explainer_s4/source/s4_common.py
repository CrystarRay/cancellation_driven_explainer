from pathlib import Path
import sys,json,hashlib,time
from functools import lru_cache
import numpy as np
import pandas as pd
import torch
ROOT=Path(__file__).resolve().parents[1]
EXP=ROOT.parent
H1=EXP/'scalable_joint_feature_h1'
F4=EXP/'tgn_feature_explainer_fex4'
F1=EXP/'historical_feature_explainer_fex1'
S3=EXP/'agop_update_readout_s3'
sys.path[:0]=[str(H1/'source'),str(F4/'source')]
import native_h1 as native
def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(name,data):
    (ROOT/name).write_text(json.dumps(data,indent=2,default=lambda x:x.item() if isinstance(x,np.generic) else str(x),allow_nan=False)+'\n')
@lru_cache(1)
def registry():
    return pd.read_csv(ROOT/'tables/queries.csv').set_index('query')
native.queries=registry
torch.set_num_threads(1)

from models import *
items=[]
components={'raw_tgat':MODEL/'ext/tgat','reddit_tgn':AUTHOR/'tgnnexplainer/xgraph/models/ext/tgn','repaired_tgn':EXP/'temporal_concept_encoding_utilization_v1/source/vendor/tgn','prefix_replay':EXP/'scalable_joint_feature_h1/source'}
for name,base in components.items():
    assert base.is_dir(),base
    for p in sorted(base.rglob('*.py')):
        items.append(dict(component=name,path=str(p),relative=str(p.relative_to(base)),sha256=sha(p)))
dump(ROOT/'configs/native_source_hashes.json',items)

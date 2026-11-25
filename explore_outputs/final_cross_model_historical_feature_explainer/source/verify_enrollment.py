"""Reconstruct the exact cohort without writing into the registered manifests."""
import sys,json
from unittest.mock import patch
import enroll
def compare(path,data):
    original=json.loads(path.read_text())
    reconstructed=json.loads(json.dumps(data,default=lambda x: x.tolist()))
    assert original==reconstructed
with patch.object(enroll,'dump',compare):enroll.run(sys.argv[1])
print(sys.argv[1],'reconstructed exactly')

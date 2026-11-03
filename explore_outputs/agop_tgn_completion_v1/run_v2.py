"""Same locked TGN experiment with full-mask rounding-bin derivative handling."""
import argparse
import copy
from pathlib import Path
from correction_v2 import FullMaskHost
from correction import HERE, VALIDATION
import run_tgn as runner
import campaign as c


def prepare():
    runs=HERE/'runs_v2'; runs.mkdir(exist_ok=False)
    for dataset in ('wikipedia','reddit'):
        parent=HERE/'runs'/f'{dataset}_tgn'; plan=copy.deepcopy(c.locked(parent))
        paths=[parent/'plan.json',parent/'qualification.json',HERE/'PROTOCOL_V2.md',
               HERE/'correction_v2.py',Path(__file__),HERE/'test_correction_v2.py',HERE/'MASK_BIN_DIAGNOSIS.json']
        plan['hashes'].update({str(p.resolve()):c.sha256_file(p) for p in paths})
        plan['v1_plan']=str(parent/'plan.json')
        plan['gradient_definition']='freeze q/k derivatives in constant fully masked finite float32 rows, including nonzero rounding bins; native output retained'
        out=runs/f'{dataset}_tgn'; out.mkdir(); c.write_json(out/'plan.json',plan)
    print('Both v2 cohorts locked, same20 queries and9 methods',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('action',choices=('prepare','run')); p.add_argument('--dataset',choices=('wikipedia','reddit'))
    args=p.parse_args()
    if args.action=='prepare': prepare()
    else:
        if args.dataset is None: p.error('--dataset required')
        runner.CorrectedHost=FullMaskHost
        runner.run(HERE/'runs_v2'/f'{args.dataset}_tgn')

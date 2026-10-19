from pathlib import Path
import json
import os
import subprocess
import time

ROOT=Path.cwd()
RUN=ROOT/'explore_outputs/tgnn_mechanism_discovery/runs/tgat_cancellation_channels'
while True:
    states=[(RUN/f'{d}_prepare/status').read_text().strip() for d in ('wikipedia','reddit')]
    if 'FAILED' in states:raise RuntimeError(f'Preparation failed: {states}')
    if states==['SUCCEEDED','SUCCEEDED']:break
    time.sleep(2)
python='/home/chenruizhang/.conda/envs/TemGX/bin/python'
env=dict(os.environ,PYTHONPATH='src',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
subprocess.run([python,'-m','sampling_cliff.cancellation_channels','lock'],check=True,env=env)
jobs={}
for dataset in ('wikipedia','reddit'):
    for split in ('development','replication'):
        job=subprocess.check_output(['sbatch','--parsable','--partition=styx','--cpus-per-task=1','--time=01:00:00',
            f'--job-name=channels-{dataset[0]}-{split[:3]}',f'--output={RUN}/{dataset}_{split}.stdout',
            f'--error={RUN}/{dataset}_{split}.stderr',str(RUN/'command.sh'),dataset,split],text=True).strip()
        jobs[f'{dataset}_{split}']=int(job)
(RUN/'jobs.json').write_text(json.dumps({'preparation':[26358,26359],'outcomes':jobs},indent=2)+'\n')
print(json.dumps(jobs),flush=True)

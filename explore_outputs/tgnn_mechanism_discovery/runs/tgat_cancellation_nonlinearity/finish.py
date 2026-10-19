from pathlib import Path
import subprocess
import time

r=Path('explore_outputs/tgnn_mechanism_discovery/runs/tgat_cancellation_nonlinearity')
while True:
    states=[]
    for d in ('wikipedia','reddit'):
        for s in ('development','replication'):
            p=r/f'{d}_{s}/status';states.append(p.read_text().strip() if p.exists() else 'PENDING')
    if 'FAILED' in states:raise RuntimeError(f'Nonlinearity run failed: {states}')
    if all(s=='SUCCEEDED' for s in states):break
    time.sleep(3)
subprocess.run(['bash',str(r/'postprocess.sh')],check=True)
print('POSTPROCESS_COMPLETE',flush=True)

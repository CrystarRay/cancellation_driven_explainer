from pathlib import Path
import subprocess
import time

run=Path('explore_outputs/tgnn_mechanism_discovery/runs/tgat_cancellation_channels')
while True:
    status=[]
    for dataset in ('wikipedia','reddit'):
        for split in ('development','replication'):
            p=run/f'{dataset}_{split}/status'
            status.append(p.read_text().strip() if p.exists() else 'PENDING')
    if 'FAILED' in status:raise RuntimeError(f'Channel scientific run failed: {status}')
    if all(s=='SUCCEEDED' for s in status):break
    time.sleep(3)
subprocess.run(['bash',str(run/'postprocess.sh')],check=True)
print('POSTPROCESS_COMPLETE',flush=True)

"""Read-only export of native fixtures for isolated external implementations."""
import hashlib
import json
from pathlib import Path
import sys
import torch

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent / 'agop_memory_event_bridge_v1'
sys.path.insert(0, str(PARENT))
from bridge import Pilot, read, write, sha

if __name__ == '__main__':
    torch.set_num_threads(1)
    p = Pilot()
    protocol = read(PARENT / 'PROTOCOL.json')
    state = p.state()
    cases = protocol['cases']
    data = {'initial': p.initial, 'full_memory': state[0], 'full_last': state[1],
            'state_dict': p.model.state_dict(), 'cases': cases,
            'start': p.start, 'stop': p.stop, 'timestamp': p.timestamp,
            'maximum_event': p.maximum_event,
            'logits': [float(p.value(c, state)) for c in cases],
            'config': p.replay.host.config}
    torch.save(data, HERE / 'fixture.pt')
    p.events.iloc[:p.stop].to_csv(HERE / 'history.csv', index=False)
    parent_hashes = {str(f.relative_to(PARENT)): sha(f) for f in PARENT.rglob('*') if f.is_file()}
    write(HERE / 'PARENT_LOCK.json', parent_hashes)
    write(HERE / 'FIXTURE.json', {'fixture_sha256': sha(HERE / 'fixture.pt'),
          'history_sha256': sha(HERE / 'history.csv'),
          'checkpoint_sha256': p.replay.host.checkpoint_sha256,
          'cases': cases, 'logits': data['logits'], 'counts': dict(p.counts)})
    print(json.dumps({'cases': len(cases), 'counts': dict(p.counts)}), flush=True)

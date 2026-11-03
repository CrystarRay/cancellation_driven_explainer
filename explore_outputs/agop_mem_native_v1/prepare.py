from pathlib import Path
import hashlib
import json
import subprocess

HERE = Path(__file__).resolve().parent
SOURCE = Path('/home/chenruizhang/projects/new_direction_for_tgnn/explore_outputs/tgnn_sota_comparison/sources/MemExplainer')
ASSETS = Path('/home/chenruizhang/projects/new_direction_for_tgnn/assets/wikipedia')

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

if __name__ == '__main__':
    (HERE / 'data').mkdir(exist_ok=True)
    for dest, source in [('ml_wikipedia.csv', 'events.csv'), ('ml_wikipedia.npy', 'edge_features.npy'), ('ml_wikipedia_node.npy', 'node_features.npy')]:
        (HERE / 'data' / dest).symlink_to(ASSETS / source)
    cfg = SOURCE / 'configs/train_link_prediction_wikipedia.json'
    (HERE / 'train_config.json').write_bytes(cfg.read_bytes())
    lock = {'source': str(SOURCE), 'commit': subprocess.check_output(['git', '-C', str(SOURCE), 'rev-parse', 'HEAD'], text=True).strip(),
            'git_status': subprocess.check_output(['git', '-C', str(SOURCE), 'status', '--porcelain'], text=True),
            'files': {str(p.relative_to(SOURCE)): sha(p) for p in SOURCE.rglob('*') if p.is_file() and p.suffix in ('.py', '.json', '.md') and '.git' not in p.parts},
            'data': {str(p): sha(p) for p in (ASSETS/'events.csv', ASSETS/'node_features.npy', ASSETS/'edge_features.npy')}}
    (HERE / 'SOURCE_LOCK.json').write_text(json.dumps(lock, indent=2)+'\n')
    print(json.dumps({'source_commit': lock['commit'], 'source_files': len(lock['files']), 'status': lock['git_status']}))

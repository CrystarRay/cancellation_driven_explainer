from pathlib import Path
import hashlib
root=Path(__file__).resolve().parents[1]
out=root/'SHA256SUMS'
def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):h.update(block)
    return h.hexdigest()
with out.open('w') as f:
    for p in sorted(root.rglob('*')):
        if p.is_file() and p!=out and '__pycache__' not in p.parts:
            f.write(f'{digest(p)}  {p.relative_to(root)}\n')

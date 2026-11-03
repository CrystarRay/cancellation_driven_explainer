"""Bounded geometry diagnostic using the frozen native TGN without model edits."""
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent / 'agop_mem_native_v1'
sys.path.insert(0, str(PARENT))
from native import Host, SOURCE

SEED = 2026110107
STOP = 140000


def write(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(2**20), b''):
            digest.update(block)
    return digest.hexdigest()


def check_runtime(start):
    if time.perf_counter() - start > 1800:
        raise RuntimeError('Prespecified 30-minute compute limit reached')


def logits(host, memory, anchor, partners, timestamp):
    partners = np.asarray(partners, dtype=np.int64)
    sources = np.full(len(partners), anchor, dtype=np.int64)
    nodes = np.r_[sources, partners]
    times = np.full(len(nodes), timestamp, dtype=np.float64)
    embeds = host.model.embedding_module.compute_embedding_original(
        memory, nodes, times, 1, n_neighbors=10)
    return host.model.affinity_score(embeds[:len(partners)], embeds[len(partners):]).reshape(-1)


def bind(memory, anchor, value):
    return memory.index_copy(0, torch.tensor([anchor]), value.reshape(1, -1))


def gradients(host, memory, case, partners):
    x = memory[case['anchor']].detach().clone().requires_grad_(True)
    z = logits(host, bind(memory, case['anchor'], x), case['anchor'], partners, case['timestamp'])
    gs = [torch.autograd.grad(z[i], x, retain_graph=i+1<len(z))[0].numpy()
          for i in range(len(z))]
    return z.detach().numpy(), np.stack(gs)


def spectrum(matrix):
    values, vectors = np.linalg.eigh((matrix + matrix.T) / 2)
    order = np.argsort(values)[::-1]
    return values[order].clip(0), vectors[:, order]


def geometry(gs, anchor):
    a = gs.T @ gs / len(gs)
    values, vectors = spectrum(a)
    mu = gs.mean(axis=0)
    fallback = np.linalg.norm(mu) <= 1e-12
    u = vectors[:, 0] if fallback else mu / np.linalg.norm(mu)
    q, _ = np.linalg.qr(np.column_stack([u, np.eye(len(u))]))
    complement = q[:, 1:]
    residual_values, residual_vectors = spectrum(complement.T @ a @ complement)
    bases = {'mean1': u[:, None], 'agop1': vectors[:, :1],
             'agop8': vectors[:, :8], 'residual7': complement @ residual_vectors[:, :7],
             'diagonal8': np.eye(len(u))[:, np.argsort(np.diag(a))[::-1][:8]]}
    rng = np.random.default_rng(SEED + anchor)
    for replicate in range(4):
        random = rng.normal(size=(len(u), 7))
        random -= u[:, None] * (u @ random)[None, :]
        bases[f'random7_{replicate}'] = np.linalg.qr(random)[0]
    for name, basis in bases.items():
        assert np.max(np.abs(basis.T @ basis - np.eye(basis.shape[1]))) < 1e-10, name
        if name.startswith(('residual', 'random')):
            assert np.max(np.abs(u @ basis)) < 1e-10, name
    return a, mu, values, residual_values, bases, fallback


def load_host():
    host = Host(PARENT / 'frozen_model.pth', stop=STOP)
    memory = torch.load(HERE / 'memory.pt', map_location='cpu', weights_only=True)
    return host, memory


def verify_lock(filename):
    lock = json.loads((HERE / filename).read_text())
    for path, digest in lock['files'].items():
        assert sha(path) == digest, path
    return lock

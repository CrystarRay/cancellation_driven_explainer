"""Download public primary-source texts for the accompanying literature review."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import json
import subprocess
import requests
from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parent
DEST = ROOT / 'source_texts'
DEST.mkdir(exist_ok=True)
SOURCES = {
    'minar': 'https://arxiv.org/html/2602.21442v1',
    'faithfulness': 'https://arxiv.org/html/2406.15156v2',
    'attention_graphs': 'https://arxiv.org/html/2502.12352v1',
    'g1': 'https://arxiv.org/html/2505.18499v3',
    'search_transformers': 'https://arxiv.org/html/2412.04703v2',
    'graphalgorithm': 'https://arxiv.org/html/2509.24260v2',
    'logicxgnn': 'https://arxiv.org/html/2503.19476v5',
    'graphshapiq': 'https://arxiv.org/html/2501.16944v2',
    'spectral_journey': 'https://arxiv.org/html/2502.08794v1',
    'robust_fidelity': 'https://arxiv.org/html/2310.01820',
    'ultra': 'https://arxiv.org/html/2310.04562',
    'discrete_nar': 'https://raw.githubusercontent.com/mlresearch/v267/main/assets/rodionov25a/rodionov25a.pdf',
    'learnable_algorithms': 'https://raw.githubusercontent.com/mlresearch/v306/main/assets/wittig26a/wittig26a.pdf',
    'grasp': 'https://raw.githubusercontent.com/mlresearch/v306/main/assets/guo26t/guo26t.pdf',
    'graphframex': 'https://proceedings.mlr.press/v198/amara22a/amara22a.pdf',
    'clrs': 'https://proceedings.mlr.press/v162/velickovic22a/velickovic22a.pdf',
    'nar_latent': 'https://proceedings.mlr.press/v231/mirjanic24a/mirjanic24a.pdf',
    'structure_interactions': 'https://raw.githubusercontent.com/mlresearch/v235/main/assets/bui24b/bui24b.pdf',
    'edge_gradients': 'https://arxiv.org/html/2508.01048v1',
}

def fetch(item):
    key, url = item
    try:
        response = requests.get(url, timeout=45)
        response.raise_for_status()
        if response.content.startswith(b'%PDF'):
            path = DEST / f'{key}.pdf'
            path.write_bytes(response.content)
            subprocess.run(['pdftotext', '-layout', str(path), str(DEST / f'{key}.txt')], check=True)
            text = (DEST / f'{key}.txt').read_text()
        else:
            soup = BeautifulSoup(response.text, 'html.parser')
            for node in soup(['script', 'style', 'nav', 'footer']):
                node.decompose()
            content = soup.find('article') or soup.find('main') or soup
            text = content.get_text('\n', strip=True)
            (DEST / f'{key}.txt').write_text(text)
        return {'id': key, 'url': url, 'resolved_url': response.url, 'status': 'downloaded', 'chars': len(text)}
    except Exception as exc:
        return {'id': key, 'url': url, 'status': 'error', 'error': str(exc)}

if __name__ == '__main__':
    with ThreadPoolExecutor(max_workers=5) as pool:
        results = list(pool.map(fetch, SOURCES.items()))
    (ROOT / 'download_manifest.json').write_text(json.dumps(results, ensure_ascii=False, indent=2))
    print(json.dumps(results, ensure_ascii=False, indent=2))

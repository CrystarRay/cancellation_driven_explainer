"""Check published examples, headline values, frozen source and document structure."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BENCH = 'project_p6b_full_sota_benchmark'
P6 = 'project_p6_retained_state_search'

def load(file):
    return json.loads(file.read_text())

def check_example(example, benchmark):
    tag = f"{example['method']}.{example['k']}"
    path = benchmark / example['selection_provenance']
    selection = load(path/'selections.json')[tag]
    record = pd.read_csv(path/'metrics.csv').set_index('tag').loc[tag]
    with np.load(path/'scores.npz') as scores, np.load(path/'native.npz') as data:
        refs = [0,1,2,*range(25,33)]
        np.testing.assert_array_equal(data['ids'][refs], example['reference_ids'])
        for field in ('keep', 'remove'):
            np.testing.assert_allclose(data[field][int(record['index'])], example[field], atol=1e-12, rtol=0)
        assert float(data['y']) == example['factual_logit']
        for index, feature in zip(selection,example['selected_features'],strict=True):
            column = data['cols'][index]
            assert (data['events'][column//172], column%172) == (feature['event_id'],feature['feature_index'])
            assert data['x'][column] == feature['factual_value']
            np.testing.assert_allclose(data['refs'][refs,column],feature['reference_values'])
            assert scores[tag][index] == feature['signed_attribution']

def main(source):
    for path in (ROOT/'code/frozen_p6').glob('*.py'):
        assert path.read_bytes() == (source/P6/'source'/path.name).read_bytes()
    model = load(ROOT/'reproducibility/manifests/p6b/models.json')
    release = load(ROOT/'reproducibility/manifests/p6/freeze.json')
    for name, expected in release['sources'].items():
        assert hashlib.sha256((ROOT/'code/frozen_p6'/name).read_bytes()).hexdigest()==expected
    assert set(model['wikipedia'])=={'11','29','47'}
    for file in (ROOT/'reproducibility/examples').glob('*.json'):
        assert file.read_bytes()==(source/BENCH/'examples'/file.name).read_bytes()
    ex=load(ROOT/'reproducibility/examples/complete_native_explanation.json')
    check_example(ex,source/BENCH)
    failure=load(ROOT/'reproducibility/examples/transfer_failure_reddit.json')
    for obj in failure.values():
        if isinstance(obj,dict) and 'selection_provenance' in obj:check_example(obj,source/BENCH)
    tab=pd.read_csv(ROOT/'tables/retrospective.csv').set_index(['dataset','method'])
    targets={'P6':('0.02694','0.26152'),'P2':('0.028971','0.33532'),'P4':('0.040759','0.42615'),
             'wrap_author8':('0.030151','0.35954'),'wrap_ig':('0.030284','0.35052'),
             'wrap_ablation':('0.029994','0.35277'),'forward':('0.027613','0.22071')}
    for method,expected in targets.items():
        for dataset,value in zip(('wiki','reddit'),expected):
            digits=len(value.split('.')[1])
            assert f"{tab.loc[(dataset,method),'panel']:.{digits}f}"==value
    deck=(ROOT/'slides/presentation.tex').read_text()
    notes=(ROOT/'slides/speaker_script.md').read_text()
    titles=re.findall(r'^\\slide\{[^}]+\}\{(.+)\}$',deck,re.M)
    assert titles==re.findall(r'^## \d+\. (.+)$',notes,re.M)
    report=(ROOT/'report/main.tex').read_text()
    used={item for group in re.findall(r'\\cite\{([^}]+)\}',report) for item in group.split(',')}
    bib=set(re.findall(r'@\w+\{([^,]+),',(ROOT/'report/references.bib').read_text()))
    assert used==bib and len(used)==7
    assert len(list((ROOT/'figures').glob('*.pdf')))==len(list((ROOT/'figures').glob('*.png')))==9
    for file,n in [('report/report.pdf',9),('slides/presentation.pdf',15)]:
        txt=subprocess.check_output(['pdftotext','-layout',str(ROOT/file),'-'],text=True)
        pages=[p.strip() for p in txt.split('\f') if p.strip()]
        assert len(pages)==n and '??' not in txt
        if n==9:assert pages[7].startswith('References') and 'Benchmark recovery' in pages[8]
        else:
            for i,page in enumerate(pages,1):assert re.search(rf'\b{i}\s*/\s*15\b',page)
    print('Verified frozen selector source, original feature examples, seven headline comparisons, citations, figures, page sequence and 15 matching speaker notes.')
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--source',type=Path,default=ROOT.parent)
    main(parser.parse_args().source)

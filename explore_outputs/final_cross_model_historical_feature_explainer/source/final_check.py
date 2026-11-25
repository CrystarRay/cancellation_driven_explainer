"""Executable delivery audit: compare native examples and public numbers to the ledger."""
from data import *
import subprocess,re
def check():
    fields=['low','singleton','expanded','high','completion']
    counts={field:sum(1 for _ in (ROOT/'runs'/field).glob('*/completed.json')) for field in fields}
    assert counts==dict(low=720,singleton=720,expanded=720,high=44,completion=720),counts
    z=pd.read_csv(ROOT/'tables/measurements.csv');roster={'P6','P2','P4','gradient','midpoint','ig','ablation','gradient_search','ig_search','ablation_search','mask','random','recency','structure','permutation','permutation_search'}
    for (ds,m),t in z.groupby(['dataset','model']):
        p=t[t.method=='P6'];n=len(p);assert n==(1152 if (ds,m)==('wiki','TGN') else 264 if ds=='uci' else 384)
        assert len(set(p['query']))==24 and set(p.worlds)=={18} and set(p.back)=={1} and set(p.differentiated)=={3}
        assert all(len(t[t.method==a])==n for a in roster)
        if ds=='uci':assert len(t[t.method=='forward_complete'])==n
        assert len(t[t.method=='owen_complete_search'])==len(t[t.method=='owen_complete'])
    for file in (ROOT/'tables').glob('example_*.json'):
        ex=json.loads(file.read_text());ds,m,se=ex['dataset'],ex['model'],ex['seed'];q,d=ex['query'],ex['width']
        stage=ROOT/f'runs/low/{ds}_{m}_{se}_{q}_{d}';k=ex['k'];key=f'P6.{k}';inds=json.loads((stage/'selections.json').read_text())[key];t=pd.read_csv(stage/'metrics.csv');ix=int(t[(t.method=='P6')&(t.k==k)]['index'].item());dim=8 if ds=='uci' else 172
        with np.load(stage/'native.npz') as a,np.load(stage/'credits.npz') as credits:
            np.testing.assert_allclose(ex['keep'],a['keep'][ix],rtol=0,atol=2e-5);np.testing.assert_allclose(ex['remove'],a['remove'][ix],rtol=0,atol=2e-5)
            for j,v in zip(inds,ex['selected_features']):
                c=a['cols'][j];assert (int(a['events'][c//dim]),int(c%dim))==(v['event_id'],v['feature_index'])
                np.testing.assert_allclose(v['signed_attribution'],credits[key][j],rtol=1e-5,atol=2e-6)
        assert json.loads((ROOT/f'tables/gate_{ds}_{m}_{se}.json').read_text())['passed']
        a=json.loads((ROOT/f'tables/independent_{ds}_{m}_{se}.json').read_text())
        assert max(a['errors']['keep']+a['errors']['remove'])<2e-5
    p=pd.read_csv(ROOT/'tables/paired.csv');tab=p.query("baseline=='gradient_search' and metric=='panel'")
    assert set(tab[tab.dataset!='uci'].status)=={'Supported win'}
    assert tab.query("dataset=='uci' and model=='TGAT'").status.item()=='Supported loss'
    assert tab.query("dataset=='uci' and model=='TGN'").status.item()=='Inconclusive'
    assert len(list((ROOT/'figures').glob('*.pdf')))==20
    def pages(f):return subprocess.check_output(['pdftotext','-layout',str(ROOT/f),'-'],text=True).split('\f')[:-1]
    deck=pages('slides/presentation.pdf');paper=pages('report/report.pdf')
    assert len(deck)==15 and all(re.search(rf'\b{i}\s*/\s*15\b',s) for i,s in enumerate(deck,1))
    assert all(len(re.sub(r'\s+','',s))>150 for s in paper)
    assert len(re.findall('^## [0-9]+\\.',(ROOT/'slides/speaker_script.md').read_text(),re.M))==15
    for r in tab.itertuples():
        assert f'{r.p6:.5f}' in '\n'.join(paper) and f'{r.other:.5f}' in '\n'.join(paper)
    for file in (ROOT/'figures').glob('*.pdf'):
        assert file.read_bytes().startswith(b'%PDF')
    print('Checked',counts,'jobs;',len(z),'method settings;',len(paper),'report pages;',len(deck),'slides; eight independently replayed historical explanations.')
if __name__=='__main__':check()

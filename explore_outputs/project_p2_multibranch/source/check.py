from explainer_p2 import *
import unittest
class NativeEvidence(unittest.TestCase):
    def test_frozen_code_and_metrics(self):
        lock=load('locks/freeze.json')
        for f,h in lock['source'].items():self.assertEqual(sha(ROOT/'source'/f),h)
        self.assertEqual(sha(ROOT/'locks/queries.json'),lock['query_hash'])
        records=queries()
        for ds,g in pd.DataFrame(records).groupby('dataset'):
            self.assertEqual(g['query'].nunique(),len(g))
            self.assertEqual(len(g[g.split=='test']),18 if ds=='wiki' else 14)
        for p in (ROOT/'runs/test').glob('*/metrics.csv'):
            df=pd.read_csv(p);final=df[df.method=='final'];np.testing.assert_array_equal(final.in_worst.to_numpy(),df[df.method=='full'].in_worst.to_numpy())
            sl=load(p.parent/'selections.json');tr=load(p.parent/'trajectory.json')
            with np.load(p.parent/'native.npz') as a:
                observed=a['y'].item();repl=a['refs'][:,a['cols']]
                self.assertEqual(len(np.unique(repl,axis=0)),33)
                for row in final.itertuples():
                    self.assertLessEqual(row.selection_worlds,28);self.assertEqual(row.verification_worlds,22)
                    tag=f'final.{row.k}';sel=sl[tag];self.assertEqual(sorted(sel),list(np.flatnonzero(a['masks'][row.mask_index])))
                    self.assertEqual(len(set(sel)),row.k)
                    trace=tr[tag]['trace'];measured=[np.mean(abs(observed-np.array(v['retained']))) for v in trace]
                    self.assertEqual(sorted(sel),sorted(trace[int(np.argmin(measured))]['mask']))
                    self.assertAlmostEqual(max(abs(observed-a['keep'][row.mask_index,:3])),row.in_worst)
    def test_public_examples(self):
        files=sorted((ROOT/'examples').glob('*.json'));self.assertEqual(len(files),12)
        for f in files:
            r=load(f);p=ROOT/f"runs/test/{r['dataset']}_{r['query_id']}_{r['predictor_seed']}";arrays=np.load(p/'native.npz')
            sel=load(p/'selections.json')['final.8']
            expected={(arrays['events'][i//172],i%172) for i in arrays['cols'][sel]}
            self.assertEqual(expected,{(i['event_id'],i['feature_index']) for i in r['selected_features']})
            self.assertEqual(r['verification_worlds'],22);self.assertEqual(len(r['reference_ids']),11)
        with self.assertRaises(ValueError):TemporalFeatureExplainerP2(feature_budget=0)
    def test_measured_logical_budget(self):
        s=pd.read_csv(ROOT/'tables/test_summary.csv')
        frames=[pd.read_csv(p) for p in (ROOT/'tables').glob('matched_*.csv') if 'intervals' not in p.name]
        self.assertEqual(sum(map(len,frames)),272)
if __name__=='__main__':unittest.main()

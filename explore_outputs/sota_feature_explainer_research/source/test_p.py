"""Tests over measured native model worlds and the frozen public wrapper."""
import ast,json,unittest
from p_core import ROOT,np
from explainer_p import TemporalFeatureExplainer
class EvidenceTests(unittest.TestCase):
    def test_six_probes(self):
        paths=list((ROOT/'runs').glob('*/*/revision_lock.json'))
        self.assertEqual(len(paths),56)
        for p in paths:
            lock=json.loads(p.read_text())
            with np.load(p.parent/'native_worlds.npz') as w:
                y=float(w['factual'])
                for k in (4,8,16,32):
                    key=str(('anchored',k));events=lock['trace'][key]
                    masks=[tuple(sorted(s)) for s,v in events]
                    self.assertEqual(len(set(masks)),6)
                    self.assertTrue(all(len(set(s))==k and min(s)>=0 and max(s)<64 for s in masks))
                    best=int(np.argmin([max(abs(y-np.array(v))) for _,v in events]))
                    picked=sorted(lock['selections'][key])
                    self.assertEqual(picked,sorted(events[best][0]))
                    ix=w['mask_indices'][list(w['keys']).index(key)]
                    self.assertEqual(picked,list(np.flatnonzero(w['masks'][ix])))
                    self.assertLess(max(abs(w['keep_logits'][ix,:3]-events[best][1])),1e-5)
    def test_public_contract(self):
        with self.assertRaises(ValueError):TemporalFeatureExplainer(feature_budget=0)
        with self.assertRaises(ValueError):TemporalFeatureExplainer(compute_budget=5)
        for path in sorted((ROOT/'traces').glob('api_*.json')):
            d=json.loads(path.read_text())
            self.assertEqual(d['native_worlds'],29)
            self.assertEqual(d['backward_calls'],1)
            self.assertEqual(len({(x['event_id'],x['feature_index']) for x in d['selected_features']}),8)
            self.assertAlmostEqual(d['retention_error'],max(abs(np.array(d['keep_logits'][:3])-d['prediction'])))
if __name__=='__main__':unittest.main()

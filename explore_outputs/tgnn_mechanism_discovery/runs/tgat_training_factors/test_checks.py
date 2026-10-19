import importlib.util
from pathlib import Path
import unittest
import numpy as np

spec=importlib.util.spec_from_file_location('factors',Path(__file__).with_name('experiment.py'))
e=importlib.util.module_from_spec(spec);spec.loader.exec_module(e)


def affine(w,d):
    return {'weights':w,'deltas':d,'paths':[{'name':str(j),'group':j,'row':0} for j in range(len(w))]}


class Checks(unittest.TestCase):
    def test_direction_swap_preserves_norm_and_changes_cancellation(self):
        a=affine([[1.,0],[1.,0]],[[1.,0],[1.,0]])
        b=affine([[1.,0],[-1.,0]],[[1.,0],[1.,0]])
        r=e.factor_case(a,b,'0')
        self.assertEqual(r['cells']['0']['C'],0)
        self.assertEqual(r['cells']['1']['C'],1)
        self.assertAlmostEqual(r['shapley']['C'][0],1)
        self.assertEqual(r['shapley']['C'][1:], [0.,0.])

    def test_global_scale_changes_threshold_without_angle(self):
        a=affine([[.001,0],[-.001,0]],[[1.,0],[1.,0]])
        b=affine([[1.,0],[-1.,0]],[[1.,0],[1.,0]])
        r=e.factor_case(a,b,'0')
        self.assertEqual(r['cells']['0']['C'],r['cells']['7']['C'])
        self.assertFalse(r['cells']['0']['strong'])
        self.assertTrue(r['cells']['7']['strong'])
        self.assertAlmostEqual(r['shapley']['strong'][1],1)

    def test_representation_only(self):
        a=affine([[1.,0],[1.,0]],[[1.,0],[1.,0]])
        b=affine([[1.,0],[1.,0]],[[1.,0],[-1.,0]])
        r=e.factor_case(a,b,'0')
        self.assertEqual(r['shapley']['C'],[0.,0.,1.])

    def test_undefined_direction_is_retained(self):
        a=affine([[0.,0],[1.,0]],[[1.,0],[1.,0]])
        self.assertEqual(e.factor_case(a,a,'0'),{'defined':False})

    def test_shapley_interaction_efficiency(self):
        rng=np.random.default_rng(47)
        for n in (2,3):
            values=dict(enumerate(rng.normal(size=1<<n)))
            self.assertAlmostEqual(sum(e.shapley(values,n)),values[(1<<n)-1]-values[0])

    def test_zero_budget(self):
        self.assertEqual(e.metrics(np.zeros(3),0)['C'],0)
        self.assertFalse(e.metrics(np.zeros(3),0)['strong'])


if __name__=='__main__':unittest.main()

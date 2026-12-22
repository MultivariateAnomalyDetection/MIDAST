import unittest
import numpy as np
from src.multivariate_statistical_test_method import ChangeDetector
from src.block_permutation import BlockPermutation

class ReferenceTests(unittest.TestCase):
    def test_reference_pairs_have_the_requested_geometry(self):
        seen=[]
        def score(a,b):
            seen.append((a[:,0].tolist(),b[:,0].tolist()))
            return 1.,abs(a.mean()-b.mean())
        d=ChangeDetector('custom',mode='enhanced',custom_test=score)
        d.calibrate(np.arange(16),2,gap=2,intra_window_step=2)
        self.assertEqual(seen,[([0,2],[5,7]),([8,10],[13,15])])
        with self.assertRaises(ValueError):
            d.fit(np.arange(16),2,gap=0,use_empirical_pvalue=True)
    def test_nonfinite_input(self):
        test=BlockPermutation(ChangeDetector("KSTest"),5,1)
        x=np.ones((5,2))
        x[0,0]=np.nan
        with self.assertRaises(ValueError):
            test.test(x,x)

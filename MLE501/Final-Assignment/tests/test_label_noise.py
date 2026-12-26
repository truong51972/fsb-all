import unittest
import numpy as np
import pandas as pd
import label_noise as audit


class NoiseTests(unittest.TestCase):
    def test_conditional_likelihoods(self):
        m = np.array([[-1]*5,[-1]*5,[1,-1,-1,-1,-1],[1,1,-1,-1,-1]])
        p = audit.forecasts(m,m,np.array([0,0,1,1]))
        self.assertAlmostEqual(p['two_rates'][0],.5/3)
        self.assertAlmostEqual(p['two_rates'][3],2.5/3)
        self.assertAlmostEqual(p['independent'][2],.75)
        self.assertGreater(p['independent'][3],p['independent'][2])

    def test_oof(self):
        d = pd.read_csv(audit.OUT/'oof.csv')
        y = pd.read_csv(audit.st.fs.DATA).hong_hoc
        np.testing.assert_array_equal(d.y,y)
        np.testing.assert_array_equal(d.region,pd.read_csv(audit.st.hs.OUT/'oof.csv').ordered_fixed)
        np.testing.assert_array_equal(d.mismatch,d.region!=y)
        self.assertEqual(len(d),d.row.nunique())

    def test_pairs(self):
        p = pd.read_csv(audit.OUT/'pairs.csv')
        self.assertTrue(pd.concat([p.left,p.right]).is_unique)
        d = pd.read_csv(audit.OUT/'oof.csv')
        for key in ['region','product','shift']:
            np.testing.assert_array_equal(d[key].iloc[p.left],d[key].iloc[p.right])
        np.testing.assert_array_equal(p.different,d.y.values[p.left]!=d.y.values[p.right])

    def test_weights(self):
        p = pd.read_csv(audit.OUT/'weight_predictions.csv')
        np.testing.assert_array_equal(p.A,pd.read_csv(audit.st.hs.OUT/'oof.csv').hgb_tuned)
        sim = pd.read_csv(audit.OUT/'simulation.csv')
        self.assertEqual(sim.seed.nunique(),200)
        self.assertTrue(sim.f1.between(0,1).all())

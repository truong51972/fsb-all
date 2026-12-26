import unittest
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import three_directions as td


class DirectionTests(unittest.TestCase):
    def test_symbolic_no_validation_fit(self):
        rng=np.random.default_rng(501)
        z=rng.normal(size=(320,8))
        hit=z[:,0]>0
        y=(z[:250,1]>0).astype(int)
        with threadpool_limits(limits=1):
            a,_,terms=td.symbolic(z,250,y,hit)
            z[250:]+=10
            b,_,other=td.symbolic(z,250,y,hit)
        self.assertEqual(len(terms),6)
        self.assertEqual(terms[0]["candidates"],616)
        self.assertEqual([v["expression"] for v in terms],[v["expression"] for v in other])
        np.testing.assert_allclose(a[:250],b[:250])

    def test_soft_boundary(self):
        v=td.edge_features(np.array([[-.3]*5,[.3]*5]))
        self.assertEqual(v.shape,(2,13))
        self.assertLess(v[0,0],v[1,0])

    def test_outputs(self):
        d=pd.read_csv(td.OUT/"comparison.csv")
        selection=pd.read_csv(td.OUT/"selection.csv")
        for seed in td.SEEDS:
            p=pd.read_csv(td.OUT/f"predictions_{seed}.csv")
            self.assertTrue(np.array_equal(p.row,np.arange(14000)))
            for r in selection[(selection.seed==seed)&selection.picked].itertuples():
                f=p[p.fold==r.fold]
                np.testing.assert_array_equal(f.selected,f[r.method])
            sub=d[d.seed==seed].set_index("method")
            errors=sub.FP+sub.FN
            self.assertTrue((errors==errors.A+sub.broken-sub.fixed).all())
            self.assertEqual(len(sub),16)

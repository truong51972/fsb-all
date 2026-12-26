import unittest
import numpy as np
import pandas as pd
import hybrid_search as hs


class HybridTests(unittest.TestCase):
    def test_ordered_optimum(self):
        from itertools import combinations_with_replacement
        rng = np.random.default_rng(501)
        x = pd.DataFrame({"mon_tai":rng.integers(1,601,60)})
        group = np.arange(len(x)) % 3
        for i,c in enumerate(hs.pt.TYPES):
            x["loai_san_pham_"+c] = group==i
        y = rng.integers(0,2,len(x))
        z = {c:np.zeros((len(x),2)) for c in ["wear","power","cooling"]}
        cuts = hs.ordered_load(x,y,z)
        self.assertTrue(np.all(np.diff(cuts)>=0))
        def quality(v):
            return (y[x.mon_tai.to_numpy()>np.array(v)[group]]-.4).sum()
        self.assertAlmostEqual(quality(cuts),max(map(quality,combinations_with_replacement(range(0,701,100),3))))

    def test_threshold(self):
        t,q = hs.threshold(np.array([0,1,1]),np.array([.2,.31,.4]))
        self.assertAlmostEqual(t,.30)
        self.assertAlmostEqual(q,1)

    def test_oof(self):
        if not (hs.OUT/"oof.csv").exists():
            self.skipTest("Run hybrid_search.py first")
        o = pd.read_csv(hs.OUT/"oof.csv",index_col="row")
        self.assertTrue(np.array_equal(o.index,np.arange(14000)))
        for r in pd.read_csv(hs.OUT/"limits.csv").iloc[:5].itertuples():
            v = o[o.split==int(r.split)]
            np.testing.assert_array_equal(v.selected,v[r.selected])

import unittest
import numpy as np
import pandas as pd
import risk_interactions as ri


class RiskTests(unittest.TestCase):
    def test_regions(self):
        oof=pd.read_csv(ri.OUT/"oof.csv")
        prev=pd.read_csv(ri.ln.OUT/"oof.csv")
        np.testing.assert_array_equal(oof["count"],prev["count"])
        np.testing.assert_array_equal(oof.y,prev.y)
        np.testing.assert_allclose(oof.two_rates,prev.two_rates)
        self.assertTrue(oof.row.is_unique)
        self.assertTrue((oof.loc[oof.wear_load,"count"]==2).all())

    def test_pairs(self):
        pairs=pd.read_csv(ri.OUT/"pairs.csv")
        d=pd.read_csv(ri.OUT/"oof.csv")
        self.assertEqual(pairs.n.sum(),(d["count"]==2).sum())
        self.assertEqual(pairs.failures.sum(),d[d["count"]==2].y.sum())
        self.assertTrue(pairs.p_min_fisher.dropna().between(0,1).all())

    def test_evaluation(self):
        g=pd.read_csv(ri.OUT/"metrics.csv")
        self.assertEqual(set(g.seed),set(ri.SEEDS))
        self.assertTrue((g.groupby(["seed","region"]).size()==11).all())
        self.assertTrue(np.isfinite(g.loss).all())
        for s in ri.SEEDS:
            regions=pd.read_csv(ri.OUT/f"slices_{s}.csv")
            self.assertEqual(len(regions),10)
            self.assertTrue((regions.n>0).all())

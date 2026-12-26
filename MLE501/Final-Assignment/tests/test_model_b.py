import unittest
import numpy as np
import pandas as pd
import model_b_search as mb

class DiscoveryTests(unittest.TestCase):
    def test_blocks(self):
        frame = pd.read_csv(mb.OUT/"dataset_A.csv",nrows=2)
        variants = {tuple(mb.cols(frame,i)) for i in range(32)}
        self.assertEqual(len(variants),32)
        self.assertFalse(set(mb.cols(frame,31)) & {"row","fold","target","error","outcome","residual","loss"})

    def test_nested_partitions(self):
        for k in range(5):
            tr,va,_ = mb.ed.load(k,3)
            self.assertFalse(set(tr.index)&set(va.index))
            nested = []
            for j in range(3):
                a,b,_ = mb.ed.load(k,j)
                self.assertFalse(set(a.index)&set(b.index))
                self.assertEqual(set(a.index)|set(b.index),set(tr.index))
                nested.extend(b.index)
            self.assertEqual(sorted(nested),sorted(tr.index))

    def test_patterns(self):
        patterns = pd.read_csv(mb.OUT/"patterns.csv")
        self.assertEqual(patterns.n.sum(),14000)
        self.assertEqual(patterns.errors.sum(),443)

    def test_scores(self):
        p = pd.read_csv(mb.OUT/"predictions.csv")
        g = pd.read_csv(mb.OUT/"search.csv")
        a = pd.read_csv(mb.OUT/"dataset_A.csv")
        np.testing.assert_array_equal(p.A,a.flag)
        self.assertTrue((p.loc[p.region==0,"B3"]==p.loc[p.region==0,"A"]).all())
        self.assertEqual(len(g[g.stage=="screen"]),5*4*32)
        self.assertEqual(g.chosen.sum(),20)
        for row in g[g.pipeline].itertuples():
            f = p[p.fold==row.fold]
            np.testing.assert_array_equal(f.selected,f[row.task])
        for row in g[g.chosen].itertuples():
            f = p[p.fold==row.fold]
            np.testing.assert_array_equal(f[row.task],f["score_"+row.task]>=row.cut)

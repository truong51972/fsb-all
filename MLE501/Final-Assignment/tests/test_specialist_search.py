import unittest

import numpy as np
import pandas as pd

import specialist_search as sp


class SpecialistTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        r,e,y,dev,hold,_ = sp.fs.load()
        x = sp.pt.matrix(r,e)
        cls.t = sp.stable.rule(x.iloc[dev],y[dev])
        cls.x = x.iloc[hold].copy()

    def test_rule_identity(self):
        _,_,flags = sp.views(self.x,self.t)
        actual = sp.hs.signals(self.x,self.t).max(axis=1)>0
        np.testing.assert_array_equal(flags.any(axis=1),actual)

    def test_isolation(self):
        raw,rich,_ = sp.views(self.x,self.t)
        for col,untouched in [('chenh_nhiet',[1,2,3]),('do_mon_dao',[0,1]),
                              ('momen_xoan',[0,2]),('toc_do_quay',[2,3])]:
            x = self.x.copy()
            x[col] += 1
            x['mon_tai'] = x.do_mon_dao*x.momen_xoan
            x['cong_suat'] = x.toc_do_quay*x.momen_xoan*2*np.pi/60
            r,z,_ = sp.views(x,self.t)
            for j in untouched:
                np.testing.assert_allclose(r[j],raw[j])
                np.testing.assert_allclose(z[j],rich[j])

    def test_nested_results(self):
        if not (sp.OUT/'comparison.csv').exists():
            self.skipTest("Run specialist_search.py first")
        sel = pd.read_csv(sp.OUT/'selection.csv')
        pred = pd.read_csv(sp.OUT/'predictions.csv')
        self.assertEqual(sel.selected.sum(),5)
        for row in sel[sel.selected].itertuples():
            f = pred[pred.fold==row.fold]
            np.testing.assert_array_equal(f.selected,f[row.method])

    def test_group_order(self):
        p = pd.DataFrame({f"{fam}_{name}":[10*i+j] for j,name in enumerate(sp.NAMES)
                          for i,fam in enumerate(sp.FAMILIES)})
        expected = [[0,1,2,3],[10,11,12,13],[20,21,22,23]]
        np.testing.assert_array_equal(sp.groups(p)[0],expected)
        np.testing.assert_array_equal(sp.groups(p[p.columns[::-1]])[0],expected)

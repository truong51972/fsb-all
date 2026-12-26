import unittest

import numpy as np
import pandas as pd
from scipy.special import expit

import shap_correction as sc


class CorrectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not (sc.OUT/"comparison.csv").exists():
            raise unittest.SkipTest("Run shap_correction.py first")
        cls.p = pd.read_csv(sc.OUT/"predictions.csv",index_col="row")
        cls.x = pd.read_csv(sc.OUT/"explanations.csv",index_col="row")

    def test_additivity(self):
        self.assertTrue(np.array_equal(self.x.index,np.arange(14000)))
        p = expit(self.x.bias+self.x[sc.GROUP_COLS].sum(axis=1))
        np.testing.assert_allclose(p,self.x.p,atol=1e-6)
        np.testing.assert_array_equal(self.p.base,self.x.p>=self.x.cut)

    def test_selected(self):
        choices = pd.read_csv(sc.OUT/"selection.csv")
        self.assertEqual(choices.chosen.sum(),5)
        for row in choices[choices.chosen].itertuples():
            mask = self.x.fold==row.fold
            np.testing.assert_array_equal(self.p.selected[mask],self.p[row.method][mask])

    def test_errors(self):
        d = pd.read_csv(sc.OUT/"comparison.csv",index_col="method")
        self.assertTrue((d.FP+d.FN==d.loc["base","FP"]+d.loc["base","FN"]+d.broken-d.fixed).all())
        self.assertTrue((self.p.fp_only<=self.p.base).all())
        self.assertTrue((self.p.fn_only>=self.p.base).all())

    def test_individual_shap(self):
        phi = pd.read_csv(sc.OUT/"individual_shap.csv",index_col="row")
        for name,features in sc.GROUPS.items():
            np.testing.assert_allclose(phi[["phi_"+c for c in features]].sum(axis=1),
                                       self.x["sh_"+name],atol=1e-7)

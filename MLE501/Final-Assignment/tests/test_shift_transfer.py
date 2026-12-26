import unittest
import numpy as np
import pandas as pd
import shift_transfer as st


class TransferTests(unittest.TestCase):
    def test_identity(self):
        x=pd.DataFrame({"a":[1.,2.,3.],"b":[2.,1.,1.]})
        np.testing.assert_allclose(st.entropy_weights(x,x),1.)
        np.testing.assert_allclose(st.domain(x,x)(x),1.)
        self.assertAlmostEqual(st.ess(np.ones(10)),10.)

    def test_label_boundary(self):
        x,b,y=st.inputs()
        self.assertEqual(x.columns.tolist(),b.columns.tolist())
        self.assertNotIn("hong_hoc",b)
        self.assertEqual(len(b),6000)
        self.assertEqual(len(y),14000)

    def test_paired_errors(self):
        m=pd.read_csv(st.OUT/"metrics.csv")
        p=pd.read_csv(st.OUT/"predictions.csv")
        self.assertEqual(len(m),12*9)
        self.assertFalse(p.duplicated(["split","row"]).any())
        for _,g in m.groupby("split"):
            baseline=g[g.method=="A"].iloc[0]
            self.assertTrue((g.FP+g.FN==baseline.FP+baseline.FN-g.fixed+g.broken).all())

import unittest
import pandas as pd
import numpy as np
import benchmark_line_b as b


class BenchmarkTests(unittest.TestCase):
    def test_line_b(self):
        raw = pd.read_csv(b.TEST)
        detail = pd.read_csv(b.OUT/"model_A.csv")
        self.assertEqual(len(detail),6000)
        np.testing.assert_array_equal(detail.row,np.arange(len(raw)))
        np.testing.assert_array_equal(detail.actual,raw.hong_hoc)
        np.testing.assert_array_equal(detail.prediction,pd.read_csv(b.OUT/"predictions.csv").A)

    def test_frozen_metrics(self):
        scores = pd.read_csv(b.OUT/"scores.csv")
        predictions = pd.read_csv(b.OUT/"predictions.csv")
        metrics = pd.read_csv(b.OUT/"metrics.csv").set_index("method")
        for c,r in metrics.iterrows():
            expected = scores[c]>r.threshold if c=="offset" else scores[c]>=r.threshold
            np.testing.assert_array_equal(expected,predictions[c])
            self.assertEqual(r.TP+r.FP+r.TN+r.FN,len(scores))
            self.assertAlmostEqual(r.f1,2*r.TP/(2*r.TP+r.FP+r.FN))

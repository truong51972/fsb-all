import unittest

import numpy as np

import physical_thresholds as pt
import feature_search as fs


class ThresholdTests(unittest.TestCase):
    def test_tails(self):
        x = np.arange(100)
        self.assertEqual(pt.split_point(x, (x < 20).astype(int), lower=True), 19.5)
        self.assertEqual(pt.split_point(x, (x >= 80).astype(int)), 79.5)

    def test_grid(self):
        configs = list(pt.subsets())
        self.assertEqual(len(set(map(tuple, configs))), 24)
        self.assertTrue(all(not {"by_type", "load"}.issubset(c) for c in configs))

    def test_fold(self):
        raw, extra, y, dev, hold, fold = fs.load()
        x = pt.matrix(raw, extra)
        tr = dev[fold[dev] != 0]
        va = dev[fold[dev] == 0]
        t = pt.learn(x.iloc[tr], y[tr])
        z = pt.transform(x.iloc[va], t)
        a = x.iloc[va]
        np.testing.assert_array_equal(z["cooling"][:,0],
                                      (a.chenh_nhiet < t["temp"]) & (a.toc_do_quay < t["rpm"]))
        np.testing.assert_array_equal(z["power"][:,0],
                                      (a.cong_suat < t["low"]) | (a.cong_suat > t["high"]))
        for data in z.values():
            self.assertTrue(np.isfinite(data).all())
            np.testing.assert_array_equal(data[:,0], data[:,1] > 0)

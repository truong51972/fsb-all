"""Run with python -m unittest test_feature_search."""
import unittest
from tempfile import TemporaryDirectory
from pathlib import Path

import numpy as np
import pandas as pd

import feature_search as fs


class SearchTests(unittest.TestCase):
    def test_design_and_masks(self):
        raw, extra, y, dev, hold, fold = fs.load()
        self.assertEqual(len(set(dev) & set(hold)), 0)
        self.assertEqual(len(dev)+len(hold), len(y))
        self.assertEqual(set(fold[dev]), set(range(fs.FOLDS)))
        self.assertNotIn("hong_hoc", raw)
        self.assertEqual(fs.features(fs.BASE, extra), ["chenh_nhiet", "cong_suat", "mon_tai"])
        subsets = {tuple(fs.features(m, extra)) for m in range(512)}
        self.assertEqual(len(subsets), 512)
        np.testing.assert_allclose(extra.cong_suat, raw.momen_xoan*raw.toc_do_quay*np.pi/30)

    def test_invalid_denominator(self):
        a = pd.read_csv(fs.DATA, nrows=2).drop(columns="hong_hoc")
        a.loc[0,"toc_do_quay"] = 0
        with self.assertRaises(ValueError):
            fs.design(a)

    def test_resume(self):
        rng = np.random.default_rng(501)
        x = rng.random((200, 3))
        y = (x[:,0] > .7).astype(int)
        with TemporaryDirectory() as d, fs.threadpool_limits(limits=1):
            args = (1, x, y, np.arange(len(x)) % fs.FOLDS, ["a"], Path(d))
            first = fs.run_one(*args)
            self.assertEqual(first, fs.run_one(*args))
            np.save(Path(d)/"1.npy", np.full(len(x), np.nan))
            self.assertEqual(first, fs.run_one(*args))

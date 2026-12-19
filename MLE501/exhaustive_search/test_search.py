import unittest

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .data import integrate, partition, read_tables, windows
from .features import BASE, FeatureBank, Quantizer, configurations, decode, encode
from .metrics import costs, fast_auc, optimal
from .rank import pareto, representatives, splits
from .screen import matrices
from .search import grid_data, grid_one


class SearchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        t = read_tables()
        cls.dev, cls.hold, cls.full, cls.future = partition(integrate(t), t)
        cls.ws = windows(cls.dev)

    def test_integrity(self):
        self.assertEqual(
            [len(self.dev), len(self.hold), len(self.full), len(self.future)],
            [11229, 3949, 15978, 9793],
        )
        self.assertTrue((self.full.query("new==1").count90 == 0).all())
        self.assertTrue((self.full.query("new==1").recency == 0).all())
        for i, (train, valid) in enumerate(self.ws[1:], 1):
            for tr, va in splits(self.dev)["inner" + str(i)]:
                self.assertLess(va.max(), valid.min())
                self.assertTrue(np.isin(va, train).all())
                self.assertLess(tr.max(), va.min())

    def test_threshold(self):
        rng = np.random.default_rng(501)
        for _ in range(20):
            p = rng.integers(0, 21, 100) / 20
            y = rng.integers(0, 2, 100)
            self.assertEqual(
                costs(y, p, optimal(y, p)).sum(),
                min(costs(y, p, t).sum() for t in [0, 1, *p]),
            )
            self.assertAlmostEqual(fast_auc(y, p), roc_auc_score(y, p))
            self.assertAlmostEqual(
                fast_auc(y, p + 0.001 * np.arange(len(y)) / 100),
                roc_auc_score(y, p + 0.001 * np.arange(len(y)) / 100),
            )
        self.assertEqual(optimal(np.array([1, 0]), np.array([0.9, 0.1])), 0.9)

    def test_config(self):
        self.assertEqual(len({encode(c) for c in configurations()}), 81920)
        self.assertEqual(decode(encode(BASE)), BASE)
        t = pd.DataFrame(
            {"auc_cv": [0.8, 0.9, 0.85, 0.7, 0.9], "cost": [4, 6, 7, 4, 6]}
        )
        self.assertEqual(set(pareto(t).index), {0, 1, 4})

    def test_quantizer(self):
        q = Quantizer(positive=True).fit(np.array([0, 0, 0.1, 0.1, 0.2]))
        out = q.transform(np.array([0, 0.1, 0.9]))
        np.testing.assert_allclose(out, [0, 0.1, 0.2])
        np.testing.assert_array_equal(
            Quantizer(positive=True).fit([0, 0]).transform([0, 0.3]), [0, 0]
        )
        np.testing.assert_allclose(
            Quantizer("log_fd").fit([1, 1, 1]).transform([1]), [1]
        )

    def test_bank(self):
        tr, va = self.ws[1]
        x = self.dev.drop(columns="is_bom")
        f = FeatureBank().fit(x.iloc[tr])
        all_x = f.transform(x.iloc[va])
        for road in range(5):
            for pay in range(4):
                cfg = (road,) + (1,) * 10 + (pay, 1, 1)
                individual = FeatureBank(cfg).fit(x.iloc[tr])
                single = individual.transform(x.iloc[va[:1]])
                np.testing.assert_allclose(
                    all_x[:, f.indices(cfg)],
                    individual.transform(x.iloc[va]),
                    atol=1e-11,
                )
                np.testing.assert_allclose(
                    single, all_x[:1, f.indices(cfg)], atol=1e-11
                )
                self.assertEqual(len(set(individual.names_)), single.shape[1])

    def test_oof(self):
        m = matrices(self.dev)
        r = grid_one(encode(BASE), grid_data(self.dev, m, "dev"), None, [(0.1, 0.5)])[0]
        self.assertAlmostEqual(r["auc_cv"], 0.83041484, places=5)
        self.assertAlmostEqual(r["cost_7"], 2381.25)
        self.assertLessEqual(r["cost"], r["cost_7"])

    def test_representatives(self):
        screen = pd.DataFrame(
            {
                "id": [encode(BASE), "a", "b", "c", "d", "e", "f", "g"],
                "auc_cv": [0.829, 0.835, 0.82, 0.834, 0.8335, 0.8345, 0.831, 0.8348],
                "cost": [2500, 2400, 2200, 2410, 2430, 2280, 2440, 2399],
                "sd": [0.01, 0.01, 0, 0.001, 0.01, 0.01, 0, 0.01],
                "features": [30, 30, 15, 30, 20, 30, 12, 30],
            }
        )
        expected = [encode(BASE), "a", "b", "c", "d", "e"]
        for seed in (0, 1):
            picks = representatives(screen.sample(frac=1, random_state=seed))
            self.assertEqual(picks.id.tolist(), expected)
        self.assertEqual(representatives(screen.assign(sd=0)).id.iloc[3], "g")
        with self.assertRaises(ValueError):
            representatives(screen.assign(cost=2400))

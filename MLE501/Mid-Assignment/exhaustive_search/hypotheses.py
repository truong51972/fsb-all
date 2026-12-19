"""One-at-a-time tests. No holdout data in this module."""

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.dummy import DummyClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from threadpoolctl import threadpool_limits

from .data import windows
from .features import BASE, FeatureBank, describe, estimator
from .metrics import fast_auc, measure


def change(pos, value=1):
    cfg = list(BASE)
    cfg[pos] = value
    return tuple(cfg)


def evaluate(dev, label, cfg, control=None):
    aucs, prob, truth = [], [], []
    for tr, va in windows(dev)[1:]:
        x = dev.drop(columns="is_bom")
        y = dev.is_bom.to_numpy()
        f = FeatureBank(cfg)
        a = f.fit_transform(x.iloc[tr])
        b = f.transform(x.iloc[va])
        names = f.get_feature_names_out()
        if control == "basic":
            use = ~np.isin(
                names,
                [
                    "pay_sq",
                    "age_sq",
                    "distance_sq",
                    "new_pay",
                    "new_called",
                    "new_night",
                ],
            )
            a, b = a[:, use], b[:, use]
        if control == "filter":
            selector = SelectKBest(f_classif, k=25).fit(a, y[tr])
            a, b = selector.transform(a), selector.transform(b)
        classifier = (
            DummyClassifier(strategy="prior")
            if control == "prior"
            else estimator(0.1, 0.5)
        )
        classifier.fit(a, y[tr])
        p = classifier.predict_proba(b)[:, 1]
        prob.extend(p)
        truth.extend(y[va])
        aucs.append(fast_auc(y[va], p))
    return dict(
        test=label,
        method=control or describe(cfg),
        features=0 if control == "prior" else a.shape[1],
        auc_cv=np.mean(aucs),
        sd=np.std(aucs),
        **{f"fold{i + 1}": v for i, v in enumerate(aucs)},
        **measure(np.array(truth), np.array(prob), 0.07),
    )


def experiments(dev):
    tests = [
        ("Nền", BASE, "prior"),
        ("Tích hợp", BASE, "basic"),
        ("Filter", BASE, "filter"),
        ("Gốc", BASE, None),
    ]
    tests += [(f"H01.{i}", change(0, i), None) for i in range(1, 5)]
    tests += [(f"H{i + 1:02}", change(i), None) for i in range(1, 11)]
    tests += [(f"H12.{i}", change(11, i), None) for i in range(1, 4)]
    tests += [("H13", change(12), None), ("H14", change(13), None)]
    with threadpool_limits(1):
        result = pd.DataFrame(
            Parallel(n_jobs=4)(delayed(evaluate)(dev, *t) for t in tests)
        ).set_index("test")
    for k in ["auc_cv", "cost", "ap", "brier"]:
        result["delta_" + k] = result[k] - result.loc["Gốc", k]
    cols = [f"fold{i + 1}" for i in range(4)]
    result["wins"] = result[cols].gt(result.loc["Gốc", cols], axis=1).sum(axis=1)
    return result

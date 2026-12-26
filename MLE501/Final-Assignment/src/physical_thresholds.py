"""Explore fold-local physical risk thresholds. Run from Final-Assignment."""
from itertools import product

import numpy as np
import pandas as pd
from joblib import Parallel, delayed, parallel_config
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import confusion_matrix
from threadpoolctl import threadpool_limits

import feature_search as fs

OUT = fs.ROOT / "runs" / "threshold_results"
TYPES = ["L", "M", "H"]
BLOCKS = ["power", "cooling", "wear", "load", "by_type"]


def matrix(raw, extra):
    return pd.concat([raw, extra[["chenh_nhiet", "cong_suat", "mon_tai"]]], axis=1)


def split_point(x, y, lower=False, minimum=15):
    """Maximize directed Gini gain for a tail containing at most 25%."""
    order = np.argsort(x)
    a = np.asarray(x)[order]
    n = len(a)
    k = np.arange(1, n)
    count = np.cumsum(y[order])[:-1]
    size, pos = (k, count) if lower else (n-k, y.sum()-count)
    good = (a[1:] > a[:-1]) & (size >= minimum) & (size <= n/4)
    if not good.any():
        raise ValueError("Too few observations for tail split")
    gain = np.maximum(pos - size*y.mean(), 0)**2 / (size*(n-size))
    i = np.argmax(np.where(good, gain, -1))
    return (a[i] + a[i+1])/2


def learn(x, y):
    y = np.asarray(y)
    wear = split_point(x.do_mon_dao, y)
    # Exclude heavy wear before looking for other mechanisms.
    ok = x.do_mon_dao.to_numpy() < wear
    p = x.cong_suat.to_numpy()
    lo = split_point(p[ok], y[ok], lower=True)
    hi = split_point(p[ok], y[ok])
    ok &= (p > lo) & (p < hi)
    dt = x.chenh_nhiet.to_numpy()
    rpm = x.toc_do_quay.to_numpy()
    candidates = []
    for t in np.arange(6, 11.01, .05):
        subset = ok & (dt < t)
        if subset.sum() < 60:
            continue
        # Bootstrap samples can tie at every admissible RPM boundary.
        try:
            r = split_point(rpm[subset], y[subset], lower=True)
        except ValueError:
            continue
        hit = subset & (rpm < r)
        n = hit.sum()
        gain = max(y[hit].sum()-n*y[ok].mean(), 0)**2/(n*(ok.sum()-n))
        candidates.append((gain, t, r))
    _, temp, speed = max(candidates)
    ok &= ~((dt < temp) & (rpm < speed))
    load = x.mon_tai.to_numpy()
    common = split_point(load[ok], y[ok])
    levels = {}
    for level in TYPES:
        sub = ok & x["loai_san_pham_"+level].to_numpy().astype(bool)
        levels[level] = split_point(load[sub], y[sub])
    return dict(wear=wear, low=lo, high=hi, temp=temp, rpm=speed, load=common, **levels)


def transform(x, limits):
    t = limits
    per_type = sum(x["loai_san_pham_"+c]*t[c] for c in TYPES)
    margins = {
        "power": np.maximum(t["low"]/x.cong_suat.clip(lower=1)-1, x.cong_suat/t["high"]-1),
        "cooling": np.minimum(1-x.chenh_nhiet/t["temp"], 1-x.toc_do_quay/t["rpm"]),
        "wear": x.do_mon_dao/t["wear"]-1,
        "load": x.mon_tai/t["load"]-1,
        "by_type": x.mon_tai/per_type-1,
    }
    return {k: np.column_stack([v > 0, v]) for k, v in margins.items()}


def subsets():
    for flags in product([False, True], repeat=3):
        for load in [[], ["load"], ["by_type"]]:
            yield [c for c, use in zip(BLOCKS, flags) if use] + load


def evaluate(parts, blocks, rf=False, predictions=None):
    ys, ps, folds = [], [], {}
    for i, (x, z, y, n) in enumerate(parts):
        X = np.column_stack([x] + [z[c] for c in blocks])
        model = (RandomForestClassifier(n_estimators=100, max_depth=8, min_samples_leaf=3,
                 class_weight="balanced", random_state=fs.SEED, n_jobs=1)
                 if rf else HistGradientBoostingClassifier(**fs.PARAMS))
        p = model.fit(X[:n], y[:n]).predict_proba(X[n:])[:, 1]
        ys.append(y[n:])
        ps.append(p)
        if len(parts)>1:
            folds[f"fold_{i}"] = fs.score(y[n:], p)["f1"]
    y, p = np.concatenate(ys), np.concatenate(ps)
    if predictions is not None:
        predictions[("RF" if rf else "HGB") + "_" + ("+".join(blocks) or "base")] = p
    _, fp, fn, tp = confusion_matrix(y, p>=.5).ravel()
    return dict(blocks="+".join(blocks) or "base", count=len(blocks),
                **fs.score(y,p), FP=fp, FN=fn, TP=tp, **folds)


def main():
    OUT.mkdir(exist_ok=True)
    raw, extra, y, dev, hold, fold = fs.load()
    x = matrix(raw, extra)
    limits, parts, diagnostics = {}, [], []
    for i in [*range(fs.FOLDS), "dev"]:
        tr, va = (dev,hold) if i=="dev" else (dev[fold[dev]!=i],dev[fold[dev]==i])
        assert not np.intersect1d(tr,va).size
        t = limits[i] = learn(x.iloc[tr],y[tr])
        idx = np.r_[tr,va]
        z = transform(x.iloc[idx],t)
        part = (x.iloc[idx].to_numpy(),z,y[idx],len(tr))
        if i=="dev":
            final = [part]
        else:
            parts.append(part)
            hit = pd.DataFrame({k:v[len(tr):,0] for k,v in z.items()}, index=va)
            hit["low"] = x.iloc[va].cong_suat < t["low"]
            hit["high"] = x.iloc[va].cong_suat > t["high"]
            hit["y"] = y[va]
            diagnostics.append(hit)
    pd.DataFrame(limits).T.to_csv(OUT/"limits.csv")
    diag = pd.concat(diagnostics)
    assert set(diag.index)==set(dev) and diag.index.is_unique
    # Only feature columns from B are allowed.
    b = pd.read_csv(fs.ROOT/"data/test.csv", usecols=list(pd.read_csv(fs.DATA,nrows=0).drop(columns="hong_hoc")))
    xb = matrix(*fs.design(b))
    flags = {k:v[:,0] for k,v in transform(xb,t).items()}
    flags.update(low=xb.cong_suat<t["low"], high=xb.cong_suat>t["high"])
    profile = []
    for c, values in flags.items():
        hit = diag[c].astype(bool)
        profile.append(dict(rule=c, n_A=hit.sum(), failures=diag.y[hit].sum(),
                            risk_A=diag.y[hit].mean(), other_A=diag.y[~hit].mean(),
                            share_A=hit.mean(),share_B=values.mean()))
    pd.DataFrame(profile).to_csv(OUT/"profile.csv",index=False)
    with parallel_config(backend="loky",inner_max_num_threads=1):
        rows = Parallel(n_jobs=6)(delayed(evaluate)(parts,s) for s in subsets())
    rank = pd.DataFrame(rows).sort_values(["f1","count","blocks"],ascending=[False,True,True])
    assert rank.blocks.nunique()==24
    rank.to_csv(OUT/"ranking.csv",index=False)
    simple = rank[rank.f1>=rank.f1.max()-.005].sort_values(["count","f1"],ascending=[True,False])
    chosen = dict.fromkeys(["base",rank.iloc[0].blocks,simple.iloc[0].blocks,
                            "power+cooling+wear+load","power+cooling+wear+by_type"])
    checks = []
    predictions = pd.DataFrame({"row": hold})
    for name in chosen:
        for rf in [False, True]:
            row = evaluate(final,[] if name=="base" else name.split("+"),rf,predictions)
            checks.append(dict(model="RF" if rf else "HGB",**row))
    predictions.to_csv(OUT/"predictions.csv", index=False)
    pd.DataFrame(checks).to_csv(OUT/"validation.csv",index=False)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()

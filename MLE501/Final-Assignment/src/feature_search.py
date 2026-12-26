"""Exhaustive feature ablation on line A. Run with python feature_search.py."""
import argparse
import hashlib
import json
import os
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from joblib import Parallel, delayed, parallel_config
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/train.csv"
OUT = ROOT / "runs" / "feature_results"
SEED = 501
FOLDS = 4
BASE = 7  # first three flags
PARAMS = dict(max_iter=60, max_leaf_nodes=15, learning_rate=0.1,
              class_weight="balanced", early_stopping=False, random_state=SEED)


def design(a):
    t, n, w = a.momen_xoan, a.toc_do_quay, a.do_mon_dao
    dt = a.nhiet_do_quy_trinh - a.nhiet_do_moi_truong
    power = t * n * (2*np.pi/60)
    if (n <= 0).any() or (dt <= 0).any():
        raise ValueError("Check rpm and temperature difference before division")
    extras = pd.DataFrame({
        "chenh_nhiet": dt,
        "cong_suat": power,
        "mon_tai": w*t,
        "tan_nhiet": dt*n,
        "tai_nhiet": power/dt,
        "vong_tich_luy": w*n,
        "nang_luong": w*power*60,
        "tai_toc_do": t/n,
        "mon_nhiet": w/dt,
    })
    # Fixed categories from the assignment, no fitted encoder or scaler.
    raw = a.drop(columns=["loai_san_pham","ca_lam_viec"]).copy()
    for col, levels in [("loai_san_pham",["L","M","H"]),("ca_lam_viec",["Sáng","Chiều","Đêm"])]:
        if not a[col].isin(levels).all():
            raise ValueError(col)
        for level in levels:
            raw[col+"_"+level] = a[col].eq(level).astype(int)
    assert np.isfinite(raw.values).all() and np.isfinite(extras.values).all()
    return raw, extras


def load():
    a = pd.read_csv(DATA)
    y = a.pop("hong_hoc").to_numpy()
    assert set(y) == {0,1}
    raw, extra = design(a)
    dev, hold = train_test_split(np.arange(len(y)),test_size=.2,stratify=y,random_state=SEED)
    fold = np.full(len(y),-1)
    for k, (_, v) in enumerate(StratifiedKFold(FOLDS,shuffle=True,random_state=SEED).split(dev,y[dev])):
        fold[dev[v]] = k
    assert (fold[hold] == -1).all() and (fold[dev] >= 0).all()
    return raw, extra, y, dev, hold, fold


def features(mask,names):
    return [c for i,c in enumerate(names) if mask & (1<<i)]


def score(y,p):
    return dict(f1=f1_score(y,p>=.5),ap=average_precision_score(y,p),roc=roc_auc_score(y,p))


def run_one(mask, x, y, fold, names, cache):
    path = cache / f"{mask}.npy"
    cols = features(mask,names)
    try:
        p = np.load(path,allow_pickle=False)
        valid = p.shape == y.shape and np.all((p>=0)&(p<=1))
    except (OSError,ValueError,EOFError):
        valid = False
    if not valid:
        selected = x[:,[True]*(x.shape[1]-len(names))+[c in cols for c in names]]
        p = np.empty(len(y))
        for k in range(FOLDS):
            v = fold==k
            model = HistGradientBoostingClassifier(**PARAMS).fit(selected[~v],y[~v])
            p[v] = model.predict_proba(selected[v])[:,1]
        assert np.all((p>=0)&(p<=1))
        tmp = path.with_suffix(f".{os.getpid()}.tmp.npy")
        np.save(tmp,p)
        tmp.replace(path)
    by_fold = [f1_score(y[fold==k],p[fold==k]>=.5) for k in range(FOLDS)]
    return dict(mask=mask,added=len(cols),features="+".join(cols) or "raw",
                **score(y,p),sd=np.std(by_fold,ddof=1),
                **{f"fold_{i}":s for i,s in enumerate(by_fold)})


def manifest():
    digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    return dict(train=digest(DATA),code=digest(Path(__file__)),seed=SEED,folds=FOLDS,
                python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,
                sklearn=sklearn.__version__,params=PARAMS,threshold=.5)


def main(jobs):
    raw,extra,y,dev,_,fold = load()
    meta = manifest()
    cache = OUT/".cache"/hashlib.sha256(json.dumps(meta,sort_keys=True).encode()).hexdigest()
    cache.mkdir(parents=True,exist_ok=True)
    x = pd.concat([raw,extra],axis=1).to_numpy(dtype=float)[dev]
    count = 2**extra.shape[1]
    print(count,"subsets,",count*FOLDS,"fits",flush=True)
    with threadpool_limits(limits=1), parallel_config(backend="loky",inner_max_num_threads=1):
        rows = Parallel(n_jobs=jobs,verbose=5)(
            delayed(run_one)(i,x,y[dev],fold[dev],list(extra),cache) for i in range(count))
    rank = pd.DataFrame(rows).sort_values(["f1","added","mask"],ascending=[False,True,True])
    assert set(rank["mask"]) == set(range(count))
    rank.to_csv(OUT/"ranking.csv",index=False)
    pd.DataFrame({"row":dev,"fold":fold[dev]}).to_csv(OUT/"splits.csv",index=False)
    (OUT/"manifest.json").write_text(json.dumps(meta,indent=2))
    print(rank.head().to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs",type=int,default=6)
    main(parser.parse_args().jobs)

"""Repeated paired checks, bootstrap rules, residual ranking and unlabeled B sensitivity."""
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, average_precision_score
from joblib import Parallel, delayed, parallel_config
from threadpoolctl import threadpool_limits
import hybrid_search as hs

fs,pt,out = hs.fs,hs.pt,hs.OUT


def rule(x,y):
    t = pt.learn(x,y)
    t.update(zip(pt.TYPES,hs.ordered_load(x,y,pt.transform(x,t),.4)))
    return t


def evaluate(x,y,tr,va,seed):
    p,t = hs.fit_predict(x,y,tr,va)
    rng = np.random.default_rng(seed)
    votes = []
    for _ in range(15):
        rows = rng.choice(tr,len(tr),replace=True)
        limits = rule(x.iloc[rows],y[rows])
        votes.append(hs.signals(x.iloc[va],limits).max(axis=1)>0)
    p["bag"] = np.mean(votes,axis=0)
    return p[["ordered","hgb","rf","gate","blend","bag","rf_base","hybrid"]]


def sensitivity(x,y):
    t = rule(x,y)
    pd.Series(t).to_csv(out/"full_limits.csv",header=["value"])
    b = pd.read_csv(fs.ROOT/"data/test.csv",usecols=lambda c:c!="hong_hoc")
    def flags(frame):
        return hs.signals(pt.matrix(*fs.design(frame)),t)>0
    base = flags(b)
    names = ["low","high","cooling","wear","load"]
    report = pd.DataFrame(base.astype(int),columns=names)
    report["alert"] = base.any(axis=1).astype(int)
    report.to_csv(out/"line_B_rules.csv",index_label="row")
    rows = []
    for col,delta in [("nhiet_do_quy_trinh",.1),("toc_do_quay",10),("momen_xoan",.5),
                      ("do_mon_dao",1),("both_temperatures",1)]:
        for sign in [-1,1]:
            copy = b.copy()
            cols = ["nhiet_do_quy_trinh","nhiet_do_moi_truong"] if col=="both_temperatures" else [col]
            copy[cols] += sign*delta
            if col=="do_mon_dao":
                copy[col] = copy[col].clip(lower=0)
            hit = flags(copy).any(axis=1)
            orig = base.any(axis=1)
            rows.append(dict(sensor=col,delta=sign*delta,alerts=hit.sum(),
                             added=(hit & ~orig).sum(),removed=(~hit & orig).sum()))
    pd.DataFrame(rows).to_csv(out/"sensitivity.csv",index=False)


def main():
    out.mkdir(exist_ok=True)
    raw,extra,y,*_ = fs.load()
    x = pt.matrix(raw,extra)
    sensitivity(x,y)
    seeds = [2026,501,730,1103,1492]
    splits = [pair for seed in seeds for pair in StratifiedKFold(5,shuffle=True,random_state=seed).split(x,y)]
    with parallel_config(backend="loky",inner_max_num_threads=1):
        result = Parallel(n_jobs=6,verbose=5)(delayed(evaluate)(x,y,tr,va,100+i)
                                             for i,(tr,va) in enumerate(splits))
    scores, residual = [], []
    for k,seed in enumerate(seeds):
        p = pd.concat(result[5*k:5*k+5]).sort_index()
        assert np.array_equal(p.index,np.arange(len(y)))
        for c in p:
            scores.append(dict(seed=seed,model=c,**hs.metrics(y,p[c]>=.5)))
            for status in [0,1]:
                subset = p.ordered==status
                residual.append(dict(seed=seed,model=c,hit=status,n=subset.sum(),
                                     prevalence=y[subset].mean(),ap=average_precision_score(y[subset],p[c][subset]),
                                     auc=roc_auc_score(y[subset],p[c][subset])))
    pd.DataFrame(scores).to_csv(out/"repeats.csv",index=False)
    pd.DataFrame(residual).to_csv(out/"residual.csv",index=False)


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()

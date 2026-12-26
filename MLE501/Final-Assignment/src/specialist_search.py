"""Mechanism-specific classifiers with nested out-of-fold stacking on line A."""
import numpy as np
import pandas as pd
from joblib import Parallel, delayed, parallel_config
from sklearn.ensemble import HistGradientBoostingClassifier, ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

import hybrid_stability as stable

hs, fs, pt = stable.hs, stable.fs, stable.pt
OUT = fs.ROOT / "runs" / "specialist_results"
NAMES = ["cooling", "power", "wear", "load"]
FAMILIES = ["direct", "clean", "trees"]
SEED = fs.SEED


def views(x, t):
    """Each view sees only its own inputs and learned boundaries at prediction."""
    d, r, w, m = x.chenh_nhiet, x.toc_do_quay, x.do_mon_dao, x.momen_xoan
    p = x.cong_suat
    typ = x[["loai_san_pham_"+c for c in pt.TYPES]].to_numpy()
    limit = typ @ np.array([t[c] for c in pt.TYPES])
    a, b = 1-d/t["temp"], 1-r/t["rpm"]
    low, high = 1-p/t["low"], p/t["high"]-1
    h = np.column_stack([np.minimum(a,b),np.maximum(low,high),w/t["wear"]-1,
                         (x.mon_tai-limit)/np.maximum(limit,1)])
    raw = [np.column_stack([d,r,d*r,d/r,r**2*d,a.clip(lower=0)*b.clip(lower=0),a,b]),
           np.column_stack([m,r,p,m/r,m*r**2,m**2/r,low,high,(low-high)**2]),
           np.column_stack([w,w**2]),
           np.column_stack([m,w,x.mon_tai,w*m**2,m*np.sqrt(w),typ,limit,x.mon_tai-limit])]
    rich = [np.column_stack([v,h[:,j],h[:,j]>0,np.tanh(50*h[:,j]),
                             np.maximum(0,h[:,j])]) for j,v in enumerate(raw)]
    return raw,rich,h>0


def experts(x,y,tr,va):
    assert not np.intersect1d(tr,va).size
    t = stable.rule(x.iloc[tr],y[tr])
    raw,rich,hit = views(x.iloc[np.r_[tr,va]],t)
    n = len(tr)
    result = {"rule":hit[n:].any(axis=1).astype(float)}
    for j,name in enumerate(NAMES):
        # Proxy cause attribution only during training. No cause labels are available.
        clean = ~np.delete(hit[:n],j,axis=1).any(axis=1)
        for family in FAMILIES:
            train = np.ones(n,dtype=bool) if family=="direct" else clean
            data = raw[j] if family=="direct" else rich[j]
            if family=="trees":
                model = ExtraTreesClassifier(n_estimators=64,min_samples_leaf=4,
                                             max_features=1.,random_state=SEED,n_jobs=1)
            else:
                model = HistGradientBoostingClassifier(max_iter=35,max_leaf_nodes=6,
                    min_samples_leaf=10,l2_regularization=1.,early_stopping=False,random_state=SEED)
            model.fit(data[:n][train],y[tr][train])
            result[family+"_"+name] = model.predict_proba(data[n:])[:,1]
    return pd.DataFrame(result,index=va)


def fold_pairs(idx,y,k):
    for a,b in StratifiedKFold(k,shuffle=True,random_state=SEED).split(idx,y[idx]):
        yield idx[a],idx[b]


def groups(p):
    return np.stack([p[[f"{family}_{c}" for c in NAMES]].to_numpy()
                     for family in FAMILIES],axis=1)


def meta_features(p):
    s = p.drop(columns="rule").to_numpy()
    mean = groups(p).mean(axis=1)
    return np.column_stack([s,mean.max(axis=1),np.sort(mean,axis=1)[:,-2],
                            1-np.prod(1-mean,axis=1),p.rule])


def combine(base,train,y):
    result = {"rule":base.rule}
    families = {}
    for family in FAMILIES:
        families[family] = base[[family+"_"+k for k in NAMES]].to_numpy()
    families["mixed"] = np.mean(list(families.values()),axis=0)
    for family,p in families.items():
        result[family+"_mean"] = p.mean(axis=1)
        result[family+"_max"] = p.max(axis=1)
        result[family+"_or"] = 1-np.prod(1-p,axis=1)
    u,v = meta_features(train),meta_features(base)
    for name, model in [
        ("stack_lr",LogisticRegression(C=.5,max_iter=500)),
        ("stack_hgb",HistGradientBoostingClassifier(max_iter=30,max_leaf_nodes=5,
             l2_regularization=5,early_stopping=False,random_state=SEED))]:
        result[name] = model.fit(u,y[train.index]).predict_proba(v)[:,1]
    result["stack_only"] = LogisticRegression(C=.5,max_iter=500).fit(
        u[:,:-1],y[train.index]).predict_proba(v[:,:-1])[:,1]
    result["guarded"] = .35*base.rule + .65*result["stack_lr"]
    return pd.DataFrame(result,index=base.index)


def separate_cuts(p,y):
    # Coordinate ascent on inner OOF scores. Stop when another pass gives no improvement.
    t,_ = hs.threshold(y,p.max(axis=1))
    cuts = np.full(p.shape[1],t)
    for _ in range(4):
        old = cuts.copy()
        for j in range(p.shape[1]):
            other = (np.delete(p,j,axis=1)>=np.delete(cuts,j)).any(axis=1)
            grid = np.arange(1,50)/50
            pred = other[:,None] | (p[:,j,None]>=grid)
            f = 2*(pred*y[:,None]).sum(axis=0)/(pred.sum(axis=0)+y.sum())
            cuts[j] = grid[np.argmin(np.where(f>=f.max()-.0001,abs(grid-cuts[j]),2))]
        if np.allclose(old,cuts):
            break
    return cuts


def outer(x,y,tr,va,k):
    inner_parts, meta_parts = [], []
    for a,b in fold_pairs(tr,y,3):
        # The threshold validation rows b are excluded even from base fits for the stacker.
        sub = pd.concat([experts(x,y,i,j) for i,j in fold_pairs(a,y,2)]).loc[a]
        base = experts(x,y,a,b)
        inner_parts.append(base)
        meta_parts.append(combine(base,sub,y))
    inner = pd.concat(inner_parts).loc[tr]
    calibration = pd.concat(meta_parts).loc[tr]
    base = experts(x,y,tr,va)
    scores = combine(base,inner,y)
    decisions = pd.DataFrame(index=va)
    choices = []
    for c in scores:
        threshold, quality = hs.threshold(y[tr],calibration[c])
        decisions[c] = (scores[c]>=threshold).astype(int)
        choices.append(dict(fold=k,method=c,threshold=threshold,inner_f1=quality))
    for family in FAMILIES+["mixed"]:
        def group(frame):
            s = groups(frame)
            return s.mean(axis=1) if family=="mixed" else s[:,FAMILIES.index(family)]
        cut = separate_cuts(group(inner),y[tr])
        name = family+"_separate"
        decisions[name] = (group(base)>=cut).any(axis=1).astype(int)
        q = hs.metrics(y[tr],(group(inner)>=cut).any(axis=1))["f1"]
        choices.append(dict(fold=k,method=name,threshold="|".join(f"{v:.2f}" for v in cut),inner_f1=q))
    best = max(row["inner_f1"] for row in choices[1:])
    pick = next(row["method"] for row in choices[1:] if row["inner_f1"]>=best-.002)
    decisions["selected"] = decisions[pick]
    for row in choices:
        row["selected"] = row["method"]==pick
    return base,scores,decisions.assign(fold=k),choices


def main():
    OUT.mkdir(exist_ok=True)
    raw,extra,y,*_ = fs.load()
    x = pt.matrix(raw,extra)
    splits = StratifiedKFold(5,shuffle=True,random_state=2026).split(x,y)
    with parallel_config(backend="loky",inner_max_num_threads=1):
        runs = Parallel(n_jobs=5,verbose=5)(delayed(outer)(x,y,tr,va,k)
                                          for k,(tr,va) in enumerate(splits))
    base,score,pred = [pd.concat([r[i] for r in runs]).sort_index() for i in range(3)]
    for name,table in zip(["experts","scores","predictions"],[base,score,pred]):
        assert np.array_equal(table.index,np.arange(len(y))) and np.isfinite(table).all().all()
        table.to_csv(OUT/(name+".csv"),index_label="row")
    pd.DataFrame([v for r in runs for v in r[3]]).to_csv(OUT/"selection.csv",index=False)
    prior = pd.read_csv(hs.OUT/"oof.csv",index_col="row")
    assert prior.split.equals(pred.fold) and np.array_equal(prior.ordered_fixed,pred.rule)
    for c in ["rf_tuned","hgb_tuned"]:
        pred[c] = prior[c]
    rows = []
    for c in pred.columns.drop("fold"):
        p = pred[c].to_numpy()
        row = dict(method=c,**hs.metrics(y,p),corrected=((p==y)&(pred.rule!=y)).sum(),
                   introduced=((p!=y)&(pred.rule==y)).sum())
        if c in score:
            row.update(ap=average_precision_score(y,score[c]),roc=roc_auc_score(y,score[c]))
        for k in range(5):
            m = pred.fold==k
            row[f"fold_{k}"] = hs.metrics(y[m],p[m])["f1"]
        rows.append(row)
    pd.DataFrame(rows).sort_values("f1",ascending=False).to_csv(OUT/"comparison.csv",index=False)


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()

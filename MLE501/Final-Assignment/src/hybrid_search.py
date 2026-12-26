"""Nested evaluation of physical rules and hybrid estimators on line A."""
import numpy as np
import pandas as pd
from joblib import Parallel, delayed, parallel_config
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, confusion_matrix, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

import feature_search as fs
import physical_thresholds as pt

OUT = fs.ROOT / "runs" / "hybrid_results"
SEED = fs.SEED


def ordered_load(x, y, z, penalty=0.4):
    """Maximize sum(y-penalty) on the extra alerts, subject to L <= M <= H."""
    keep = ~np.any([z[c][:,0] for c in ["wear","power","cooling"]], axis=0)
    load = x.mon_tai.to_numpy()
    grid = np.arange(0, np.ceil(load.max()/100)*100+101, 100)
    scores = []
    for c in pt.TYPES:
        group = keep & x["loai_san_pham_"+c].to_numpy().astype(bool)
        # Each bin i counts values in (grid[i], grid[i+1]].
        idx = np.maximum(0,np.ceil(load[group]/100).astype(int)-1)
        sums = np.bincount(idx, weights=y[group]-penalty,minlength=len(grid))
        scores.append(sums[::-1].cumsum()[::-1])
    l, m, h = scores
    left = np.maximum.accumulate(l)
    right = np.maximum.accumulate(h[::-1])[::-1]
    # Center the tie interval to avoid systematically aggressive cutoffs.
    def center(v):
        ix = np.flatnonzero(np.isclose(v,v.max()))
        return ix[len(ix)//2]
    j = center(left+m+right)
    return grid[[center(l[:j+1]),j,j+center(h[j:])]]


def signals(a, t):
    low = (t["low"]-a.cong_suat)/t["low"]
    high = a.cong_suat/t["high"]-1
    cool = np.minimum(1-a.chenh_nhiet/t["temp"],1-a.toc_do_quay/t["rpm"])
    wear = a.do_mon_dao/t["wear"]-1
    limit = sum(a["loai_san_pham_"+c]*t[c] for c in pt.TYPES)
    return np.column_stack([low, high, cool, wear, (a.mon_tai-limit)/limit.clip(lower=1)])


def fit_predict(x,y,tr,va):
    a,b = x.iloc[tr],x.iloc[va]
    yt = y[tr]
    t = pt.learn(a,yt)
    z = pt.transform(a,t)
    idx = np.r_[tr,va]
    both = x.iloc[idx]
    n = len(tr)
    common = signals(both,dict(t,**dict.fromkeys(pt.TYPES,t["load"])))
    out = {"common":(common[n:].max(axis=1)>0).astype(float)}
    for penalty,label in [(.25,"recall"),(.55,"strict"),(.4,"ordered")]:
        cuts = ordered_load(a,yt,z,penalty)
        limits = dict(t,**dict(zip(pt.TYPES,cuts)))
        margins = signals(both,limits)
        flag = margins.max(axis=1)>0
        out[label] = flag[n:].astype(float)
    hits = (margins>0).astype(float)
    smooth = np.tanh(margins/np.array([.04,.02,.02,.01,.04]))
    out["soft"] = .5+.5*smooth[n:].max(axis=1)
    raw = both.to_numpy()
    invariant = both.drop(columns=["nhiet_do_moi_truong","nhiet_do_quy_trinh","ca_lam_viec_Sáng",
                                   "ca_lam_viec_Chiều","ca_lam_viec_Đêm"]).to_numpy()
    X = np.column_stack([raw,margins,hits])
    def predict(model, data):
        return model.fit(data[:n],yt).predict_proba(data[n:])[:,1]
    def forest():
        return RandomForestClassifier(n_estimators=90,max_depth=8,min_samples_leaf=3,
                                      class_weight="balanced",random_state=SEED,n_jobs=1)
    out["rf_base"] = predict(forest(),raw)
    out["rf"] = predict(forest(),X)
    out["rf_invariant"] = predict(forest(),np.column_stack([invariant,margins,hits]))
    out["extra"] = predict(ExtraTreesClassifier(n_estimators=100,min_samples_leaf=4,
                            random_state=SEED,n_jobs=1),X)
    out["hgb"] = predict(HistGradientBoostingClassifier(**fs.PARAMS),X)
    out["hgb_plain"] = predict(HistGradientBoostingClassifier(max_iter=45,max_leaf_nodes=7,
                               l2_regularization=3,random_state=SEED,early_stopping=False),X)
    out["logit"] = predict(LogisticRegression(C=.2,max_iter=500),np.column_stack([smooth,hits]))
    scaled = StandardScaler().fit(invariant[:n]).transform(invariant)
    out["logit_context"] = predict(LogisticRegression(C=.1,max_iter=500),
                                    np.column_stack([smooth,hits,scaled]))
    # Separate conditional models inside and outside the rule region.
    gate = np.zeros(len(va))
    for state in (False,True):
        train, test = flag[:n]==state, flag[n:]==state
        if test.any():
            model = HistGradientBoostingClassifier(max_iter=30,max_leaf_nodes=5,l2_regularization=5,
                                                    early_stopping=False,random_state=SEED)
            gate[test] = model.fit(X[:n][train],yt[train]).predict_proba(X[n:][test])[:,1]
    out["gate"] = gate
    out["blend"] = np.mean([out[k] for k in ["gate","extra","logit","hgb_plain"]],axis=0)
    out["hybrid"] = .65*out["blend"]+.35*out["ordered"]
    return pd.DataFrame(out,index=va),limits


def threshold(y,score,weights=None):
    grid = np.arange(5,96,5)/100
    w = np.ones(len(y)) if weights is None else weights
    hit = np.asarray(score)[:,None]>=grid
    tp = (hit*(w*y)[:,None]).sum(axis=0)
    quality = 2*tp/((w*y).sum()+(hit*w[:,None]).sum(axis=0))
    i = np.argmin(np.where(quality>=quality.max()-.001,abs(grid-.5),2))
    return grid[i],quality[i]


def outer(x,y,tr,va,label):
    assert not np.intersect1d(tr,va).size
    splits = StratifiedKFold(3,shuffle=True,random_state=SEED)
    inner = pd.concat([fit_predict(x,y,tr[i],tr[j])[0] for i,j in splits.split(tr,y[tr])]).loc[tr]
    scores,limits = fit_predict(x,y,tr,va)
    assert np.isfinite(scores).all().all() and len(inner)==len(tr) and inner.index.is_unique
    # Development-only simulation of a warmer operating regime.
    air = x.nhiet_do_moi_truong.iloc[tr].to_numpy()
    w = np.exp(np.clip((air-air.mean())/air.std(),-2,2))
    preds = {}
    history = []
    for c in scores:
        for policy in ["fixed","tuned","warm"]:
            if policy=="fixed":
                t,q = .5,f1_score(y[tr],inner[c]>=.5)
            else:
                t,q = threshold(y[tr],inner[c],w if policy=="warm" else None)
            key = c+"_"+policy
            preds[key] = (scores[c]>=t).astype(int)
            history.append(dict(split=label,method=key,threshold=t,inner_f1=q))
    eligible = [r for r in history if not r["method"].endswith("_warm")]
    peak = max(r["inner_f1"] for r in eligible)
    pick = next(r["method"] for r in eligible if r["inner_f1"]>=peak-.005)
    preds["selected"] = preds[pick]
    limits.update(split=label,selected=pick)
    return pd.DataFrame(preds,index=va).assign(split=label),scores,limits,history


def metrics(y,p):
    tn,fp,fn,tp = confusion_matrix(y,p,labels=[0,1]).ravel()
    return dict(f1=2*tp/(2*tp+fp+fn),precision=tp/max(1,tp+fp),recall=tp/(tp+fn),
                TP=tp,FP=fp,FN=fn,alerts=tp+fp)


def main():
    OUT.mkdir(exist_ok=True)
    raw,extra,y,*_ = fs.load()
    x = pt.matrix(raw,extra)
    splits = [(i,j,str(k)) for k,(i,j) in enumerate(
        StratifiedKFold(5,shuffle=True,random_state=2026).split(x,y))]
    for name,v in [("hot",x.nhiet_do_moi_truong),("fast",x.toc_do_quay),
                   ("low_delta",-x.chenh_nhiet)]:
        mask = (v>=v.quantile(.8)).to_numpy()
        splits.append((np.flatnonzero(~mask),np.flatnonzero(mask),name))
    with parallel_config(backend="loky",inner_max_num_threads=1):
        runs = Parallel(n_jobs=6,verbose=5)(delayed(outer)(x,y,*s) for s in splits)
    pd.DataFrame([r[2] for r in runs]).to_csv(OUT/"limits.csv",index=False)
    pd.DataFrame([h for r in runs for h in r[3]]).to_csv(OUT/"selection.csv",index=False)
    pred = pd.concat([r[0] for r in runs[:5]]).sort_index()
    assert np.array_equal(pred.index,np.arange(len(y)))
    pred.to_csv(OUT/"oof.csv",index_label="row")
    scores = pd.concat([r[1] for r in runs[:5]]).sort_index()
    pd.DataFrame([dict(model=c,ap=average_precision_score(y,scores[c]),roc=roc_auc_score(y,scores[c]))
                  for c in scores]).to_csv(OUT/"ranking.csv",index=False)
    rows = []
    for label,p in [("pooled",pred)]+[(s[2],r[0]) for s,r in zip(splits,runs)]:
        for c in pred.columns.drop("split"):
            rows.append(dict(split=label,method=c,n=len(p),**metrics(y[p.index],p[c])))
    pd.DataFrame(rows).to_csv(OUT/"metrics.csv",index=False)


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()

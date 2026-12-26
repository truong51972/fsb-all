"""Train-only nested SHAP error correction. No test input."""
import numpy as np
import pandas as pd
import shap
from joblib import Parallel, delayed, parallel_config
from scipy.special import expit, logit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits
import hybrid_stability as st

fs, hs, pt = st.fs, st.hs, st.pt
OUT = fs.ROOT / "runs" / "correction_results"
MECH = ["low", "high", "cooling", "wear", "load"]
GROUPS = {
    "thermal": ["nhiet_do_moi_truong","nhiet_do_quy_trinh","chenh_nhiet","gap_cooling","hit_cooling"],
    "power": ["toc_do_quay","momen_xoan","cong_suat","gap_low","gap_high","hit_low","hit_high"],
    "wear": ["do_mon_dao","gap_wear","hit_wear"],
    "load": ["mon_tai","gap_load","hit_load"],
    "operations": ["loai_san_pham_L","loai_san_pham_M","loai_san_pham_H",
                   "ca_lam_viec_Sáng","ca_lam_viec_Chiều","ca_lam_viec_Đêm"]
}
GROUP_COLS = ["sh_"+k for k in GROUPS]


def explain(x,y,tr,va):
    assert not np.intersect1d(tr,va).size
    t = st.rule(x.iloc[tr],y[tr])
    block = x.iloc[np.r_[tr,va]].copy()
    m = hs.signals(block,t)
    block[["gap_"+k for k in MECH]] = m
    block[["hit_"+k for k in MECH]] = (m>0).astype(float)
    assert sorted(sum(GROUPS.values(),[]))==sorted(block.columns)
    model = HistGradientBoostingClassifier(**fs.PARAMS).fit(block.iloc[:len(tr)].values,y[tr])
    result = block.iloc[len(tr):].copy()
    v = result.to_numpy()
    s = shap.TreeExplainer(model,feature_perturbation="tree_path_dependent")(v)
    margin = model.decision_function(v)
    np.testing.assert_allclose(s.values.sum(axis=1)+s.base_values,margin,atol=1e-6)
    phi = pd.DataFrame(s.values,columns=result.columns,index=result.index)
    for name,cols in GROUPS.items():
        result["sh_"+name] = phi[cols].sum(axis=1)
    mass = result[GROUP_COLS].abs().to_numpy()
    total = mass.sum(axis=1).clip(min=1e-12)
    frac = mass/total[:,None]
    result["sh_dominance"] = frac.max(axis=1)
    result["sh_entropy"] = -(frac*np.log(frac.clip(min=1e-12))).sum(axis=1)
    result["sh_conflict"] = 1-abs(s.values.sum(axis=1))/total
    result["sh_thermal_share"] = frac[:,0]
    result["p"] = expit(margin)
    result["bias"] = np.broadcast_to(np.asarray(s.base_values).reshape(-1),len(v))
    return pd.concat([result,phi.add_prefix("phi_")],axis=1)


def fit_meta(train,test,y):
    yt = y[train.index]
    cols = [c for c in train if c!="bias" and not c.startswith("phi_")]
    individual = [c for c in train if c.startswith("phi_")]
    raw = [c for c in cols if not c.startswith("sh_")]
    sh = ["p"]+[c for c in cols if c.startswith("sh_")]
    threshold,_ = hs.threshold(yt,train.p)
    a = train.p.to_numpy()>=threshold
    b = test.p.to_numpy()>=threshold

    def fit(features,mask=None,flip=False):
        mask = np.ones(len(train),dtype=bool) if mask is None else mask
        target = 1-yt if flip else yt
        if mask.sum()<80 or min(target[mask].sum(),(1-target[mask]).sum())<8:
            return None
        model = HistGradientBoostingClassifier(max_iter=35,max_leaf_nodes=5,
                min_samples_leaf=20,l2_regularization=3,early_stopping=False,random_state=fs.SEED)
        model.fit(train.loc[mask,features],target[mask])
        return model.predict_proba(test[features])[:,1]

    out = dict(base=test.p.to_numpy(),raw=fit(raw),shap=fit(sh),full=fit(cols))
    out["individual"] = fit(["p"]+individual)
    out["expanded"] = fit(cols+individual)
    fp = fit(cols,a,True)
    fn = fit(cols,~a)
    pos = out["full"] if fp is None else 1-fp
    neg = out["full"] if fn is None else fn
    out["dual"] = np.where(b,pos,neg)
    # Sentinel scores preserve all untouched decisions for one-sided corrections.
    out["fp_only"] = np.where(b,pos,0.)
    out["fn_only"] = np.where(b,1.,neg)
    out["routed"] = out["dual"].copy()
    ta = train[GROUP_COLS].to_numpy().argmax(axis=1)
    tb = test[GROUP_COLS].to_numpy().argmax(axis=1)
    for j in range(len(GROUPS)):
        expert = fit(cols,a & (ta==j),True)
        if expert is not None:
            mask = b & (tb==j)
            out["routed"][mask] = 1-expert[mask]
    out["route_both"] = out["routed"].copy()
    for j in range(len(GROUPS)):
        # For rejected alerts, inspect the strongest negative contribution.
        ta_neg = train[GROUP_COLS].to_numpy().argmin(axis=1)
        tb_neg = test[GROUP_COLS].to_numpy().argmin(axis=1)
        expert = fit(cols+individual,(~a) & (ta_neg==j))
        if expert is not None:
            mask = (~b) & (tb_neg==j)
            out["route_both"][mask] = expert[mask]
    # Prior-adjust balanced HGB odds, then apply a damped log-odds correction.
    adjusted = logit(out["base"].clip(1e-6,1-1e-6))+logit(yt.mean())
    out["logit_blend"] = expit(.3*adjusted+.7*logit(out["dual"].clip(1e-6,1-1e-6)))
    out["cascade"] = np.where(abs(out["dual"]-.5)<.25,out["routed"],out["dual"])
    return pd.DataFrame(out,index=test.index),threshold


def split(idx,y,n):
    for a,b in StratifiedKFold(n,shuffle=True,random_state=fs.SEED).split(idx,y[idx]):
        yield idx[a],idx[b]


def outer(x,y,tr,va,k):
    meta,calib = [],[]
    for a,b in split(tr,y,3):
        inner = pd.concat([explain(x,y,i,j) for i,j in split(a,y,2)]).loc[a]
        val = explain(x,y,a,b)
        meta.append(val)
        calib.append(fit_meta(inner,val,y)[0])
    train = pd.concat(meta).loc[tr]
    inner = pd.concat(calib).loc[tr]
    test = explain(x,y,tr,va)
    scores,t = fit_meta(train,test,y)
    pred = pd.DataFrame(index=va)
    rows = []
    for c in scores:
        cut,q = hs.threshold(y[tr],inner[c])
        if c=="base":
            assert t==cut
        pred[c] = (scores[c]>=cut).astype(int)
        rows.append(dict(fold=k,method=c,cut=cut,inner_f1=q))
    chosen = max(rows[1:],key=lambda row:row["inner_f1"])["method"]
    pred["selected"] = pred[chosen]
    for row in rows:
        row["chosen"] = row["method"]==chosen
    test["fold"] = k
    test["cut"] = t
    return test,pred,scores,rows


def main():
    raw,extra,y,*_ = fs.load()
    x = pt.matrix(raw,extra)
    splits = StratifiedKFold(5,shuffle=True,random_state=2026).split(x,y)
    with parallel_config(backend="loky",inner_max_num_threads=1):
        runs = Parallel(n_jobs=5,verbose=5)(delayed(outer)(x,y,tr,va,k)
                                           for k,(tr,va) in enumerate(splits))
    info,pred,scores = [pd.concat([r[i] for r in runs]).sort_index() for i in range(3)]
    for frame in [info,pred,scores]:
        assert np.array_equal(frame.index,np.arange(len(y))) and np.isfinite(frame.values).all()
    old = pd.read_csv(hs.OUT/"oof.csv",index_col="row")
    np.testing.assert_array_equal(pred.base,old.hgb_tuned)
    assert (pred.fp_only<=pred.base).all() and (pred.fn_only>=pred.base).all()
    OUT.mkdir(exist_ok=True)
    info.filter(regex="^phi_").to_csv(OUT/"individual_shap.csv",index_label="row")
    info = info[["fold","p","cut","bias"]+[c for c in info if c.startswith("sh_")]].copy()
    info["outcome"] = np.select([(pred.base==1)&(y==1),pred.base==1,y==1],["TP","FP","FN"],default="TN")
    info["driver"] = info[GROUP_COLS].idxmax(axis=1).str[3:]
    for name,frame in [("explanations",info),("predictions",pred),("scores",scores)]:
        frame.to_csv(OUT/(name+".csv"),index_label="row")
    pd.DataFrame([v for r in runs for v in r[3]]).to_csv(OUT/"selection.csv",index=False)
    rows = []
    for c in pred:
        row = dict(method=c,**hs.metrics(y,pred[c]),fixed=((pred[c]==y)&(pred.base!=y)).sum(),
                   broken=((pred[c]!=y)&(pred.base==y)).sum())
        if c in scores and c not in ["fp_only","fn_only"]:
            row.update(ap=average_precision_score(y,scores[c]),roc=roc_auc_score(y,scores[c]))
        for k in range(5):
            m = info.fold==k
            row[f"fold_{k}"] = hs.metrics(y[m],pred[c][m])["f1"]
        rows.append(row)
    result = pd.DataFrame(rows).set_index("method")
    f = result.filter(regex="^fold_")
    result["wins"] = f.gt(f.loc["base"]).sum(axis=1)
    result["pass_gate"] = (result.wins>=4)&(result.f1>result.loc["base","f1"])&(result.FN<=result.loc["base","FN"])
    result.to_csv(OUT/"comparison.csv")
    print(result[["f1","FP","FN","fixed","broken","wins","pass_gate"]])
    print(pd.crosstab(info.driver,info.outcome))


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()

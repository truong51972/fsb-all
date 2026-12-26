"""Train on A, use only B covariates for transport and diagnostic splits."""
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax
from joblib import Parallel, delayed, parallel_config
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
import hybrid_stability as st

OUT = st.fs.ROOT / "runs" / "transfer_results"
MODELS = ["A","ratio","sqrt","physical","physical_ratio","entropy"]
PILOTS = [501,730,1492]


def inputs():
    a=pd.read_csv(st.fs.DATA)
    y=a.pop("hong_hoc").values
    b=pd.read_csv(st.fs.DATA.with_name("test.csv"),usecols=list(a))
    return st.pt.matrix(*st.fs.design(a)),st.pt.matrix(*st.fs.design(b)),y


def domain(x,b):
    # Fit all scaling on source, then classify the source and target origin.
    sc=StandardScaler().fit(x)
    z=np.vstack([sc.transform(x),sc.transform(b)])
    model=LogisticRegression(C=.3,max_iter=400).fit(z,np.r_[np.zeros(len(x)),np.ones(len(b))])
    def ratio(v):
        return np.exp(model.decision_function(sc.transform(v)))*len(x)/len(b)
    return ratio


def weights(x,b):
    w=np.zeros(len(x))
    # No target labels enter the domain model.
    for v in np.array_split(np.random.default_rng(501).permutation(len(x)),3):
        u=np.setdiff1d(np.arange(len(x)),v)
        w[v]=domain(x.iloc[u],b)(x.iloc[v])
    return w


def entropy_weights(x,b):
    # Exponential tilting with a small ridge penalty for collinear columns.
    scale=StandardScaler().fit(x)
    z=scale.transform(x)-scale.transform(b).mean(axis=0)
    def objective(theta):
        score=z@theta
        return logsumexp(score)+.0005*(theta@theta), z.T@softmax(score)+.001*theta
    opt=minimize(objective,np.zeros(z.shape[1]),method="L-BFGS-B",jac=True)
    if not opt.success:
        raise RuntimeError(opt.message)
    return len(x)*softmax(z@opt.x)


def ess(w):
    return w.sum()**2/(w@w)


def fit(x,b,y,tr,va):
    assert not np.intersect1d(tr,va).size
    a=x.iloc[tr]
    raw=a.iloc[:,:11]
    target=b.iloc[:,:11]
    w=weights(raw,target).clip(.05,10)
    ew=entropy_weights(a,b)
    val=x.iloc[va]
    ratio=domain(raw,target)(val.iloc[:,:11])
    data=x.iloc[np.r_[tr,va]]
    gaps=st.hs.signals(data,st.rule(a,y[tr]))
    full=np.column_stack([data,gaps,gaps>0])
    reduced=np.column_stack([data[["chenh_nhiet","cong_suat","mon_tai","toc_do_quay","do_mon_dao"]],
                             gaps,gaps>0])
    out=pd.DataFrame(index=va)
    out["ratio_eval"]=ratio
    for name in MODELS:
        X=reduced if name.startswith("physical") else full
        mass=w if "ratio" in name else np.sqrt(w) if name=="sqrt" else np.ones(len(w))
        if name=="entropy":
            mass=ew
        model=HistGradientBoostingClassifier(**st.fs.PARAMS)
        model.fit(X[:len(tr)],y[tr],sample_weight=mass/mass.mean())
        out[name]=model.predict_proba(X[len(tr):])[:,1]
    return out


def evaluate(x,b,y,tr,va,label):
    split=StratifiedKFold(3,shuffle=True,random_state=501)
    inner=pd.concat([fit(x,b,y,tr[i],tr[j]) for i,j in split.split(tr,y[tr])]).loc[tr]
    s=fit(x,b,y,tr,va)
    pred=pd.DataFrame(index=va)
    choices=[]
    w=inner.ratio_eval.values.clip(.05,10)
    for c in MODELS:
        for tilted in [False,True]:
            t,q=st.hs.threshold(y[tr],inner[c],w if tilted else None)
            name=c+("_weighted_cut" if tilted else "")
            pred[name]=(s[c]>=t).astype(int)
            choices.append(dict(split=label,method=name,cut=t,inner_f1=q,weighted=tilted))
    return pred.assign(split=label),s,choices


def main():
    OUT.mkdir(exist_ok=True)
    x,b,y=inputs()
    raw,target=x.iloc[:,:11],b.iloc[:,:11]
    # OOF origin AUC on both sources using the same class proportions in each fold.
    domains=[]
    for i in range(3):
        ia=np.arange(len(x))%3==i
        ib=np.arange(len(b))%3==i
        f=domain(raw[~ia],target[~ib])
        domains.extend([(0,v) for v in f(raw[ia])]+[(1,v) for v in f(target[ib])])
    z,r=np.array(domains).T
    print("Origin AUC",roc_auc_score(z,r),flush=True)
    pd.DataFrame({"source_B":z,"ratio":r}).to_csv(OUT/"origin.csv",index=False)
    tests=[(i,j,str(k)) for k,(i,j) in enumerate(StratifiedKFold(5,shuffle=True,random_state=2026).split(x,y))]
    # Holdout selection uses only a separate pilot subset of A and unlabeled B.
    for seed in PILOTS:
        rng=np.random.default_rng(seed)
        pilot,pool=np.split(rng.permutation(len(y)),[3500])
        odds=domain(raw.iloc[pilot],target)(raw.iloc[pool]).clip(.05,10)
        va=rng.choice(pool,2100,replace=False,p=odds/odds.sum())
        tests.append((np.setdiff1d(np.arange(len(y)),va),va,"proxy_"+str(seed)))
    balance=[]
    w=weights(raw,target)
    for name,idx,wt in [("A",np.arange(len(x)),np.ones(len(x))),
                        ("raw_ratio",np.arange(len(x)),w),
                        ("entropy",np.arange(len(x)),entropy_weights(x,b)),
                        ("clipped",np.arange(len(x)),w.clip(.05,10)),
                        ("sqrt",np.arange(len(x)),np.sqrt(w.clip(.05,10)))]+[
                        (key,v,np.ones(len(v))) for _,v,key in tests[5:]]:
        mean=np.average(x.iloc[idx],axis=0,weights=wt)
        smd=(mean-b.mean())/x.std()
        balance.append(dict(sample=name,n=len(idx),ess=ess(wt),mean_abs=smd.abs().mean(),
                            max_abs=smd.abs().max(),**smd.to_dict()))
    pd.DataFrame(balance).to_csv(OUT/"balance.csv",index=False)
    with parallel_config(backend="loky",inner_max_num_threads=1):
        runs=Parallel(n_jobs=6,verbose=5)(delayed(evaluate)(x,b,y,*args) for args in tests)
    pd.DataFrame([v for r in runs for v in r[2]]).to_csv(OUT/"cuts.csv",index=False)
    oof,scores=[pd.concat([r[i] for r in runs[:5]]).sort_index() for i in [0,1]]
    assert np.array_equal(oof.index,np.arange(len(y)))
    np.testing.assert_array_equal(oof.A,pd.read_csv(st.hs.OUT/"oof.csv").hgb_tuned)
    pd.concat([r[0] for r in runs]).to_csv(OUT/"predictions.csv",index_label="row")
    scores.to_csv(OUT/"scores.csv",index_label="row")
    metrics=[]
    for label,p in [("pooled",oof)]+[(args[2],r[0]) for args,r in zip(tests,runs)]:
        truth=y[p.index]
        for c in p.columns.drop("split"):
            a=p[c].values
            row=dict(split=label,method=c,**st.hs.metrics(truth,a),
                     fixed=((p.A!=truth)&(a==truth)).sum(),broken=((p.A==truth)&(a!=truth)).sum())
            if label=="pooled":
                row["ap"]=average_precision_score(y,scores[c.removesuffix("_weighted_cut")])
                row["weighted_f1"]=f1_score(y,a,sample_weight=scores.ratio_eval.clip(.05,10))
            metrics.append(row)
    summary=pd.DataFrame(metrics)
    summary.to_csv(OUT/"metrics.csv",index=False)
    print(summary.pivot(index="method",columns="split",values="f1").round(5).to_string())


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()

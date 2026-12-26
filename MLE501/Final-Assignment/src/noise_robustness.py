"""Evaluate disagreement weighting without changing assessment labels."""
import numpy as np
import pandas as pd
from joblib import Parallel, delayed, parallel_config
from sklearn.model_selection import StratifiedKFold
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits
import label_noise as audit

st, OUT = audit.st,audit.OUT


def folds(ids,y,k):
    for a,b in StratifiedKFold(k,shuffle=True,random_state=501).split(ids,y[ids]):
        yield ids[a],ids[b]


def predict(x,y,tr,va):
    assert not np.intersect1d(tr,va).size
    mismatch = np.zeros(len(y),dtype=bool)
    for a,b in folds(tr,y,3):
        t=st.rule(x.iloc[a],y[a])
        mismatch[b]=(st.hs.signals(x.iloc[b],t).max(axis=1)>0)!=y[b]
    fit=st.rule(x.iloc[tr],y[tr])
    ids=np.r_[tr,va]
    v=st.hs.signals(x.iloc[ids],fit)
    X=np.column_stack([x.iloc[ids],v,v>0])
    n=len(tr)
    scores=pd.DataFrame(index=va)
    for name,w in [("A",1.),("half",.5),("quarter",.25),("exclude",0.)]:
        model=HistGradientBoostingClassifier(**st.fs.PARAMS)
        model.fit(X[:n],y[tr],sample_weight=np.where(mismatch[tr],w,1.))
        scores[name]=model.predict_proba(X[n:])[:,1]
    return scores


def outer(x,y,tr,va,k):
    inner=pd.concat([predict(x,y,i,j) for i,j in folds(tr,y,3)]).loc[tr]
    s=predict(x,y,tr,va)
    p=pd.DataFrame(index=va)
    rows=[]
    for name in s:
        t,f=st.hs.threshold(y[tr],inner[name])
        p[name]=(s[name]>=t).astype(int)
        rows.append(dict(fold=k,method=name,threshold=t,inner_f1=f))
    pick=max(rows,key=lambda a:a["inner_f1"])["method"]
    p["selected"]=p[pick]
    return p.assign(fold=k),s,rows


def main():
    raw,extra,y,*_=st.fs.load()
    x=st.pt.matrix(raw,extra)
    OUT.mkdir(exist_ok=True)
    splits=StratifiedKFold(5,shuffle=True,random_state=2026).split(x,y)
    with parallel_config(backend="loky",inner_max_num_threads=1):
        runs=Parallel(n_jobs=5)(delayed(outer)(x,y,tr,va,k) for k,(tr,va) in enumerate(splits))
    pred,s=[pd.concat([run[i] for run in runs]).sort_index() for i in range(2)]
    assert np.array_equal(pred.index,np.arange(len(y)))
    np.testing.assert_array_equal(pred.A,pd.read_csv(st.hs.OUT/"oof.csv").hgb_tuned)
    rows=[]
    for name in pred.columns.drop("fold"):
        p=pred[name]
        r=dict(method=name,**st.hs.metrics(y,p),fixed=((p==y)&(pred.A!=y)).sum(),
               broken=((p!=y)&(pred.A==y)).sum())
        if name in s:
            r["ap"]=average_precision_score(y,s[name])
        for k in range(5):
            m=pred.fold==k
            r[f"fold_{k}"]=st.hs.metrics(y[m],p[m])["f1"]
        rows.append(r)
    result=pd.DataFrame(rows).set_index("method")
    f=result.filter(regex="^fold_")
    result["wins"]=f.gt(f.loc["A"]).sum(axis=1)
    result["pass_gate"]=(result.wins>=4)&(result.f1>result.loc["A","f1"])&(result.FN<=result.loc["A","FN"])
    result.to_csv(OUT/"weighting.csv")
    pred.to_csv(OUT/"weight_predictions.csv",index_label="row")
    pd.DataFrame([q for r in runs for q in r[2]]).to_csv(OUT/"weight_selection.csv",index=False)
    print(result.to_string())


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()

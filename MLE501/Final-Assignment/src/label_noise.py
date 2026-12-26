"""Train-only audit of stochastic failure mechanisms. Never relabel or remove observations."""
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, fisher_exact
from sklearn.metrics import log_loss, brier_score_loss, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import HistGradientBoostingClassifier
from joblib import Parallel, delayed, parallel_config
from threadpoolctl import threadpool_limits
import hybrid_stability as st

OUT = st.fs.ROOT / "runs" / "noise_results"
NAMES = ["low_power","high_power","cooling","wear","load"]
SEED = 2026


def bands(m):
    flags = m>0
    count = flags.sum(1)
    group = np.where(count==0,"none",np.where(count>1,"multiple",np.array(NAMES)[m.argmax(1)]))
    return count,group


def rate(y,mask):
    return (y[mask].sum()+.5)/(mask.sum()+1)


def forecasts(m,v,y):
    n,g = bands(m)
    k,h = bands(v)
    low,high = rate(y,n==0),rate(y,n>0)
    p = np.where(k>0,high,low)
    q = np.full(len(k),low)
    for name in NAMES+["multiple"]:
        if np.any(g==name):
            q[h==name] = rate(y,g==name)
        else:
            q[h==name] = high
    single = rate(y,n==1)
    multi = rate(y,n>1) if np.any(n>1) else single
    return dict(constant=np.full(len(k),rate(y,np.ones(len(y),dtype=bool))),
                two_rates=p,
                independent=1-(1-low)*((1-single)/(1-low))**k,
                by_count=np.select([k==0,k==1],[low,single],default=multi),
                by_type=q)


def wilson(k,n):
    z=1.96
    mid=(k+z*z/2)/(n+z*z)
    width=z*np.sqrt(k*(1-k/n)+z*z/4)/(n+z*z)
    return mid-width,mid+width


def summarize(frame,keys):
    rows=[]
    for name,d in frame.groupby(keys,observed=True):
        values = name if isinstance(name,tuple) else (name,)
        n=len(d)
        k=int(d.y.sum())
        lo,hi=wilson(k,n)
        rows.append(dict(zip(keys,values),n=n,failures=k,rate=k/n,lower=lo,upper=hi,
                         mismatches=int(d.mismatch.sum()),mismatch_rate=d.mismatch.mean()))
    return pd.DataFrame(rows)


def simulate(x,truth,seed):
    # Freeze covariates and generate a fresh label per row, then relearn all thresholds.
    rng=np.random.default_rng(seed)
    y=(rng.random(len(x))<np.where(truth,.80,.02)).astype(int)
    pred=np.zeros(len(y),dtype=bool)
    for i,j in StratifiedKFold(5,shuffle=True,random_state=SEED).split(x,y):
        t=st.rule(x.iloc[i],y[i])
        pred[j]=st.hs.signals(x.iloc[j],t).max(axis=1)>0
    return dict(seed=seed,positive=y.sum(),fp=int((pred & (y==0)).sum()),
                fn=int((~pred & (y==1)).sum()),f1=f1_score(y,pred),
                known_f1=f1_score(y,truth),boundary_changes=int((pred!=truth).sum()))


def local_pairs(x,y,flag,raw):
    # Keep product, shift and physical region fixed. Use mutual nearest neighbors once.
    z=StandardScaler().fit_transform(x.iloc[:,:5])
    groups=raw.assign(region=flag).groupby(["loai_san_pham","ca_lam_viec","region"]).indices
    rows=[]
    for (_,_,side),idx in groups.items():
        if len(idx)<2:
            continue
        dist,nn=NearestNeighbors(n_neighbors=1).fit(z[idx]).kneighbors()
        j=nn[:,0]
        i=np.arange(len(idx))
        keep=(j[j]==i)&(i<j)
        for a,b,v in zip(idx[keep],idx[j[keep]],dist[keep,0]):
            rows.append(dict(region=side,left=a,right=b,distance=v,different=int(y[a]!=y[b])))
    return pd.DataFrame(rows)


def main(reps=200):
    OUT.mkdir(exist_ok=True)
    raw=pd.read_csv(st.fs.DATA)
    y=raw.pop("hong_hoc").to_numpy()
    x=st.pt.matrix(*st.fs.design(raw))
    frames=[]
    for fold,(tr,va) in enumerate(StratifiedKFold(5,shuffle=True,random_state=SEED).split(x,y)):
        t=st.rule(x.iloc[tr],y[tr])
        m=st.hs.signals(x.iloc[tr],t)
        v=st.hs.signals(x.iloc[va],t)
        k,h=bands(v)
        probs=forecasts(m,v,y[tr])
        # A flexible comparator sees all measurements, interactions and flags.
        features=np.column_stack([x,st.hs.signals(x,t),st.hs.signals(x,t)>0])
        model=HistGradientBoostingClassifier(max_leaf_nodes=7,max_iter=40,learning_rate=.1,
                early_stopping=False,l2_regularization=3,random_state=501)
        probs["flexible"]=model.fit(features[tr],y[tr]).predict_proba(features[va])[:,1]
        d=pd.DataFrame(probs,index=va)
        d["fold"]=fold
        d["y"]=y[va]
        d["region"]=(k>0).astype(int)
        d["count"]=k
        d["mechanism"]=h
        d["margin"]=v.max(axis=1)
        d["mismatch"]=(d.region!=d.y).astype(int)
        frames.append(d)
    d=pd.concat(frames).sort_index()
    assert np.array_equal(d.index,np.arange(len(y)))
    assert np.isfinite(d[list(probs)]).all().all()
    d["near"]=d.margin.abs()<=.01
    d["product"]=raw.loai_san_pham
    d["shift"]=raw.ca_lam_viec
    d["batch"]=d.index//1400
    d.to_csv(OUT/"oof.csv",index_label="row")
    for keys in [["region"],["count"],["mechanism"],["region","near"],["region","fold"]]:
        summarize(d,keys).to_csv(OUT/("_".join(keys)+".csv"),index=False)
    metrics=[]
    for c in probs:
        for key,g in [("pooled",d),*list(d.groupby("fold"))]:
            metrics.append(dict(model=c,fold=key,logloss=log_loss(g.y,g[c]),
                        brier=brier_score_loss(g.y,g[c]),auc=roc_auc_score(g.y,g[c]),
                        f1=f1_score(g.y,g[c]>=.5)))
    pd.DataFrame(metrics).to_csv(OUT/"metrics.csv",index=False)
    tests=[]
    for side,g in d.groupby("region"):
        for c in ["product","shift","batch","near"]+(["mechanism"] if side else []):
            tab=pd.crosstab(g[c],g.y)
            p=fisher_exact(tab)[1] if tab.shape==(2,2) else chi2_contingency(tab)[1]
            tests.append(dict(region=side,feature=c,p=p))
    tests=pd.DataFrame(tests)
    tests["bonferroni"]=(tests.p*len(tests)).clip(upper=1)
    tests.to_csv(OUT/"tests.csv",index=False)
    pairs=local_pairs(x,y,d.region.values,raw)
    pairs.to_csv(OUT/"pairs.csv",index=False)
    print("Duplicate inputs:",raw.duplicated().sum(),flush=True)
    print(summarize(d,["region","near"]),flush=True)
    print(pd.DataFrame(metrics).query("fold=='pooled'"),flush=True)
    truth=st.hs.signals(x,st.rule(x,y)).max(axis=1)>0
    with parallel_config(backend="loky",inner_max_num_threads=1):
        sims=Parallel(n_jobs=6,verbose=5)(delayed(simulate)(x,truth,501+i) for i in range(reps))
    pd.DataFrame(sims).to_csv(OUT/"simulation.csv",index=False)


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()

"""Train-only comparison of local reversals, latent states and symbolic residuals."""
from itertools import combinations
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from joblib import Parallel, delayed, parallel_config
from sklearn.decomposition import PCA, FactorAnalysis
from sklearn.mixture import GaussianMixture
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits
import hybrid_stability as st

OUT = st.fs.ROOT / "runs" / "direction_results"
SEEDS = (2026,501,730)
BLOCKS = ["edge","latent","symbol"]
NAMES = ["air","process","rpm","torque","wear","delta","power","load"]
KEYS = ["A"]+["+".join(c for i,c in enumerate(BLOCKS) if k & (1<<i)) for k in range(1,8)]


def edge_features(m):
    # Soft estimates of OR over the five boundaries at three scales.
    out=[]
    for scale in [.002,.01,.04]:
        q=expit(m/scale)
        out.extend([1-(1-q).prod(axis=1),q.sum(axis=1),(q*(1-q)).sum(axis=1)])
    order=np.sort(m,axis=1)
    out.extend([order[:,-1],order[:,-2],order[:,-1]-order[:,-2],np.abs(m).min(axis=1)])
    return np.column_stack(out)


def latent_features(z,n):
    pca=PCA(n_components=3,svd_solver="full").fit(z[:n])
    coord=pca.transform(z)
    residual=z-pca.inverse_transform(coord)
    factor=FactorAnalysis(n_components=3,random_state=501).fit(z[:n])
    gmm=GaussianMixture(5,random_state=501,reg_covar=1e-4,n_init=2).fit(z[:n])
    p=gmm.predict_proba(z)
    X=np.column_stack([coord,np.linalg.norm(residual,axis=1),residual,
                       factor.transform(z),factor.score_samples(z),p,
                       gmm.score_samples(z),-(p*np.log(p.clip(1e-12))).sum(axis=1)])
    return X,p,pca.explained_variance_ratio_.sum()


def expressions(z):
    # Enumerate bounded depth-two expressions, with protected positive denominator.
    for i,j in combinations(range(z.shape[1]),2):
        a,b=z[:,i],z[:,j]
        u,v=NAMES[i],NAMES[j]
        yield f"{u}*{v}",a*b
        yield f"abs({u}-{v})",np.abs(a-b)
        yield f"min({u},{v})",np.minimum(a,b)
        yield f"max({u},{v})",np.maximum(a,b)
        for k,w in enumerate(NAMES):
            if k in (i,j):
                continue
            c=z[:,k]
            yield f"({u}+{v})/(1+abs({w}))",(a+b)/(1+np.abs(c))
            yield f"({u}-{v})*{w}",(a-b)*c
            yield f"({u}*{v})+{w}",a*b+c


def symbolic(z,n,y,hit):
    # Greedy sparse least squares on residuals from two risk levels.
    names,arrays=zip(*expressions(z))
    mat=np.column_stack(arrays)
    del arrays
    center=mat[:n].mean(0)
    sd=mat[:n].std(0).clip(1e-8)
    mat-=center
    mat/=sd
    means=np.array([y[hit[:n]==s].mean() for s in [False,True]])
    prior=means[hit.astype(int)]
    target=y-prior[:n]
    residual=target.copy()
    chosen=[]
    for _ in range(6):
        gain=np.abs(mat[:n].T@residual)
        gain[chosen]=-1
        chosen.append(int(gain.argmax()))
        A=mat[:n,chosen]
        coef=np.linalg.solve(A.T@A+10*np.eye(len(chosen)),A.T@target)
        residual=target-A@coef
    terms=mat[:,chosen]
    score=np.clip(prior+terms@coef,0,1)
    details=[dict(rank=r+1,expression=names[j],coef=coef[r],mean=center[j],sd=sd[j],
                  p0=means[0],p1=means[1],candidates=len(names)) for r,j in enumerate(chosen)]
    return np.column_stack([terms,terms@coef]),score,details


def reverse(X,y,n,hit,leaf):
    # Search for subregions whose majority contradicts the physical decision.
    pred=hit[n:].astype(int)
    records=[]
    for side in [0,1]:
        train=hit[:n]==side
        valid=hit[n:]==side
        tree=DecisionTreeClassifier(min_samples_leaf=leaf,max_depth=5,random_state=501)
        tree.fit(X[:n][train],y[train])
        a=tree.apply(X[:n][train])
        b=tree.apply(X[n:][valid])
        for node in np.unique(a):
            rate=y[train][a==node].mean()
            if (rate>.5 and not side) or (rate<.5 and side):
                ids=np.flatnonzero(valid)[b==node]
                pred[ids]=1-side
                records.append((side,int((a==node).sum()),rate,ids))
    return pred,records


def fit(x,y,tr,va,report=False):
    assert not np.intersect1d(tr,va).size
    t=st.rule(x.iloc[tr],y[tr])
    n=len(tr)
    frame=x.iloc[np.r_[tr,va]]
    m=st.hs.signals(frame,t)
    hit=m.max(1)>0
    X=np.column_stack([frame,m,m>0])
    numeric=frame.iloc[:,[0,1,2,3,4,11,12,13]].values
    z=StandardScaler().fit(numeric[:n]).transform(numeric)
    edge=edge_features(m)
    latent,prob,variance=latent_features(z,n)
    sym,score,terms=symbolic(z,n,y[tr],hit)
    blocks=[edge,latent,sym]
    scores=pd.DataFrame(index=va)
    for k,key in enumerate(KEYS):
        mat=np.column_stack([X]+[block for j,block in enumerate(blocks) if k & (1<<j)])
        model=HistGradientBoostingClassifier(**st.fs.PARAMS).fit(mat[:n],y[tr])
        scores[key]=model.predict_proba(mat[n:])[:,1]
    scores["formula"]=score[n:]
    scores["rule"]=hit[n:].astype(float)
    scores["margin"]=m[n:].max(axis=1)
    rows,states=[],[]
    if report:
        for leaf in [5,12,25,50]:
            p,logs=reverse(np.column_stack([X,edge]),y[tr],n,hit,leaf)
            scores[f"flip_{leaf}"]=p
            for side,size,rate,ids in logs:
                rows.append(dict(leaf=leaf,side=side,train_n=size,train_rate=rate,
                                 n=len(ids),failures=int(y[va[ids]].sum())))
        for state in range(prob.shape[1]):
            mask=prob[n:].argmax(1)==state
            states.append(dict(state=state,n=mask.sum(),failures=y[va][mask].sum(),
                               alerts=hit[n:][mask].sum(),variance=variance))
    return scores,terms,rows,states


def run_fold(x,y,tr,va,k,seed):
    split=StratifiedKFold(3,shuffle=True,random_state=501)
    inner=pd.concat([fit(x,y,tr[i],tr[j])[0] for i,j in split.split(tr,y[tr])]).loc[tr]
    s,terms,rows,states=fit(x,y,tr,va,True)
    p=pd.DataFrame(index=va)
    choices=[]
    for c in KEYS+["formula"]:
        t,q=st.hs.threshold(y[tr],inner[c])
        p[c]=(s[c]>=t).astype(int)
        choices.append(dict(method=c,cut=t,inner_f1=q))
    # Tune a global offset of the decision boundary in relative units.
    grid=np.r_[0,np.arange(-10,11)[np.arange(-10,11)!=0]/1000]
    quality=[f1_score(y[tr],inner.margin>t) for t in grid]
    ix=int(np.argmax(quality))
    p["offset"]=(s.margin>grid[ix]).astype(int)
    choices.append(dict(method="offset",cut=grid[ix],inner_f1=quality[ix]))
    pick=max(choices,key=lambda r:r["inner_f1"])["method"]
    p["selected"]=p[pick]
    for c in ["rule","flip_5","flip_12","flip_25","flip_50"]:
        p[c]=s[c].astype(int)
    for r in choices:
        r["picked"]=r["method"]==pick
    for items in [choices,terms,rows,states]:
        for r in items:
            r.update(seed=seed,fold=k)
    return p.assign(fold=k),s,choices,terms,rows,states


def main():
    OUT.mkdir(exist_ok=True)
    raw,e,y,*_=st.fs.load()
    x=st.pt.matrix(raw,e)
    jobs=[(tr,va,k,seed) for seed in SEEDS for k,(tr,va) in enumerate(
        StratifiedKFold(5,shuffle=True,random_state=seed).split(x,y))]
    with parallel_config(backend="loky",inner_max_num_threads=1):
        results=Parallel(n_jobs=5,verbose=5)(delayed(run_fold)(x,y,*args) for args in jobs)
    for j,name in enumerate(["selection","terms","reversals","states"],2):
        pd.DataFrame([r for res in results for r in res[j]]).to_csv(OUT/(name+".csv"),index=False)
    rows=[]
    for seed in SEEDS:
        runs=[res for res,args in zip(results,jobs) if args[-1]==seed]
        p,s=[pd.concat([r[i] for r in runs]).sort_index() for i in [0,1]]
        assert np.array_equal(p.index,np.arange(len(y))) and np.isfinite(s).all().all()
        if seed==2026:
            np.testing.assert_array_equal(p.A,pd.read_csv(st.hs.OUT/"oof.csv").hgb_tuned)
        p.to_csv(OUT/f"predictions_{seed}.csv",index_label="row")
        s.to_csv(OUT/f"scores_{seed}.csv",index_label="row")
        for c in p.columns.drop("fold"):
            a=p[c]
            r=dict(seed=seed,method=c,**st.hs.metrics(y,a),fixed=((a==y)&(p.A!=y)).sum(),
                   broken=((a!=y)&(p.A==y)).sum())
            if c in KEYS+["formula"]:
                r.update(ap=average_precision_score(y,s[c]),roc=roc_auc_score(y,s[c]))
            for k in range(5):
                mask=p.fold==k
                r[f"fold_{k}"]=f1_score(y[mask],a[mask])
            rows.append(r)
    res=pd.DataFrame(rows)
    parts=[]
    for seed,d in res.groupby("seed"):
        d=d.set_index("method")
        f=d.filter(regex="^fold_")
        d["wins"]=f.gt(f.loc["A"]).sum(axis=1)
        d["pass_gate"]=(d.wins>=4)&(d.f1>d.loc["A","f1"])&(d.FN<=d.loc["A","FN"])
        parts.append(d)
    pd.concat(parts).to_csv(OUT/"comparison.csv")
    print(res.groupby("method").f1.mean().sort_values(ascending=False))


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()

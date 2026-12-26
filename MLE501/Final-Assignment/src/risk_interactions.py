"""Train-only conditional risk, cross-fitted interactions and two-rate null simulation."""
from itertools import combinations
import numpy as np
import pandas as pd
from scipy.stats import fisher_exact
from joblib import Parallel, delayed, parallel_config
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import log_loss, brier_score_loss, roc_auc_score, average_precision_score, f1_score
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.pipeline import make_pipeline
from threadpoolctl import threadpool_limits
import label_noise as ln

st, NAMES = ln.st, ln.NAMES
OUT = st.fs.ROOT / "runs" / "interaction_results"
PAIRS = list(combinations(range(5),2))
SEEDS = [2026,501,730,1103,1492]


def inputs():
    r,e,y,*_=st.fs.load()
    return st.pt.matrix(r,e), y


def cross_margins(x,y,seed):
    margins=np.zeros((len(y),5))
    for i,j in StratifiedKFold(5,shuffle=True,random_state=seed).split(x,y):
        margins[j]=st.hs.signals(x.iloc[j],st.rule(x.iloc[i],y[i]))
    return margins


def stats(m,y):
    hit=m>0
    n=hit.sum(axis=1)
    base=y[n==1].mean()
    gaps=[]
    tests=[]
    for i,j in PAIRS:
        pair=(n==2)&hit[:,i]&hit[:,j]
        ref=(n==1)&(hit[:,i]|hit[:,j])
        if pair.sum()<3 or ref.sum()==0:
            gaps.append(0.)
            continue
        tests.append(fisher_exact([[y[pair].sum(),(1-y[pair]).sum()],
                                   [y[ref].sum(),(1-y[ref]).sum()]])[1])
        p=(y[pair].sum()+y[ref].sum())/(pair.sum()+ref.sum())
        se=np.sqrt(p*(1-p)*(1/pair.sum()+1/ref.sum()))
        gaps.append((y[pair].mean()-y[ref].mean())/max(se,1.e-9))
    return dict(min_fisher=min(tests,default=1.),multi_gap=y[n>=2].mean()-base,wear_load_z=gaps[-1],
                max_abs_z=max(abs(a) for a in gaps),**{f"z{i}{j}":g for (i,j),g in zip(PAIRS,gaps)})


def simulate(x,prob,seed):
    y=(np.random.default_rng(seed).random(len(x))<prob).astype(int)
    return stats(cross_margins(x,y,ln.SEED),y)


def audit(x,y,reps):
    m=cross_margins(x,y,ln.SEED)
    hit=m>0
    n=hit.sum(axis=1)
    obs=stats(m,y)
    ref=st.hs.signals(x,st.rule(x,y)).max(axis=1)>0
    # Composite null: hold X and the fitted reference surface fixed, resample and refit.
    prob=np.where(ref,y[ref].mean(),y[~ref].mean())
    with parallel_config(backend="loky",inner_max_num_threads=1):
        draws=Parallel(n_jobs=6,verbose=5)(delayed(simulate)(x,prob,30000+s) for s in range(reps))
    sims=pd.DataFrame(draws)
    sims.to_csv(OUT/"null.csv",index=False)
    rows=[]
    for i,j in PAIRS:
        pair=(n==2)&hit[:,i]&hit[:,j]
        single=(n==1)&(hit[:,i]|hit[:,j])
        if not pair.any():
            continue
        a,b=int(y[pair].sum()),int(y[single].sum())
        tab=[[a,int(pair.sum()-a)],[b,int(single.sum()-b)]]
        lo,hi=ln.wilson(a,pair.sum())
        z=obs[f"z{i}{j}"]
        corrected=(1+(sims.max_abs_z>=abs(z)).sum())/(reps+1) if pair.sum()>=3 else np.nan
        rows.append(dict(pair=NAMES[i]+"+"+NAMES[j],n=pair.sum(),failures=a,rate=y[pair].mean(),
                         lower=lo,upper=hi,ref_n=single.sum(),ref_fail=b,ref_rate=y[single].mean(),
                         fisher=fisher_exact(tab)[1],p_max=corrected,
                         p_min_fisher=(1+(sims.min_fisher<=fisher_exact(tab)[1]).sum())/(reps+1)
                         if pair.sum()>=3 else np.nan))
    pd.DataFrame(rows).sort_values("n",ascending=False).to_csv(OUT/"pairs.csv",index=False)
    print("Observed",obs,"p gap",(1+(sims.multi_gap.abs()>=abs(obs["multi_gap"])).sum())/(reps+1),flush=True)


def forecast(x,y,i,j,scan_pairs=False):
    t=st.rule(x.iloc[i],y[i])
    idx=np.r_[i,j]
    z=x.iloc[idx]
    margins=st.hs.signals(z,t)
    m,v=margins[:len(i)],margins[len(i):]
    hit=margins>0
    n=hit.sum(axis=1)
    two=ln.forecasts(m,v,y[i])
    out=pd.DataFrame({k:two[k] for k in ["two_rates","by_count","independent","by_type"]},index=j)
    out["count"]=n[len(i):]
    out["wear_load"]=hit[len(i):,3]&hit[len(i):,4]&(out["count"]==2)
    # Pattern-specific estimates shrink toward the single/no-trigger base.
    codes=hit@2**np.arange(5)
    rates=np.where(out["count"]>0,ln.rate(y[i],n[:len(i)]==1),ln.rate(y[i],n[:len(i)]==0))
    for prior in [10,50]:
        size=np.bincount(codes[:len(i)],minlength=32)
        pos=np.bincount(codes[:len(i)],weights=y[i],minlength=32)
        k=codes[len(i):]
        out["pool"+str(prior)]=(pos[k]+prior*rates)/(size[k]+prior)
    pair_data=np.column_stack([hit[:,a]&hit[:,b] for a,b in PAIRS])
    basic=np.column_stack([z,margins,hit,n])
    rich=np.column_stack([basic,pair_data,np.maximum(margins,0),
                          np.sort(margins,axis=1)[:,-2:],np.tanh(margins*25)])
    # Scan each observed pair of raw/derived inputs using training-only tertiles.
    scan=[]
    for name in ["nhiet_do_moi_truong","nhiet_do_quy_trinh","toc_do_quay","momen_xoan",
                 "do_mon_dao","mon_tai","chenh_nhiet","cong_suat"]:
        scan.append((name,z[name].values))
    scan.extend([(c,z[c].values) for c in z if c.startswith(("loai_san","ca_lam"))])
    for side in [0,1]:
        train=(n[:len(i)]>0)==side
        test=(n[len(i):]>0)==side
        if scan_pairs:
            binned=[]
            for name,values in scan:
                cuts=np.unique(np.quantile(values[:len(i)][train],[1/3,2/3])) if values.max()>1 else [.5]
                binned.append((name,np.searchsorted(cuts,values),cuts))
            prior=y[i][train].mean()
            best=None
            for (c,u,cu),(d,w,cw) in combinations(binned,2):
                ids=3*u+w
                size=np.bincount(ids[:len(i)][train],minlength=9)
                count=np.bincount(ids[:len(i)][train],weights=y[i][train],minlength=9)
                ok=(size>=max(30,.04*train.sum()))&(size<.6*train.sum())
                scale=np.sqrt(np.maximum(1e-8,size*prior*(1-prior)*(1-size/train.sum())))
                stat=np.where(ok,np.abs(count-size*prior)/scale,-1)
                q=stat.argmax()
                if best is None or stat[q]>best[0]:
                    best=(stat[q],ids==q,c,d,q,count[q]/max(1,size[q]),cu,cw)
            _,mask,c,d,q,rate,cu,cw=best
            out.loc[j[test],"slice"]=mask[len(i):][test].astype(int)
            out.loc[j[test],"slice_rule"]=f"{c}[{q//3}] {np.round(cu,4)} & {d}[{q%3}] {np.round(cw,4)}"
            out.loc[j[test],"train_gap"]=rate-prior
        for name,model,data in [
            ("linear",make_pipeline(StandardScaler(),LogisticRegression(C=.002,max_iter=400)),basic),
            ("quadratic",make_pipeline(StandardScaler(),PolynomialFeatures(2,include_bias=False),
                       LogisticRegression(C=.0001,max_iter=400)),basic),
            ("extra",ExtraTreesClassifier(n_estimators=50,min_samples_leaf=35,random_state=501,n_jobs=1),rich),
            ("hgb",HistGradientBoostingClassifier(max_iter=30,max_leaf_nodes=5,l2_regularization=5,
                   min_samples_leaf=35,early_stopping=False,random_state=501),rich)]:
            model.fit(data[:len(i)][train],y[i][train])
            out.loc[j[test],name]=model.predict_proba(data[len(i):][test])[:,1]
    return out


def outer(x,y,tr,va,k):
    inner=pd.concat([forecast(x,y,tr[i],tr[j]) for i,j in
        StratifiedKFold(3,shuffle=True,random_state=501).split(tr,y[tr])]).loc[tr]
    out=forecast(x,y,tr,va,scan_pairs=True)
    meta=[]
    out["selected"]=out.two_rates
    for side in [0,1]:
        mask=(inner["count"]>0)==side
        truth=y[tr][mask]
        options=[]
        for col in inner.columns.drop(["count","wear_load"]):
            for w in ([1.] if col=="two_rates" else [.25,.5,1.]):
                p=inner.two_rates[mask]*(1-w)+inner[col][mask]*w
                options.append((log_loss(truth,p),col,w))
        loss,name,w=min(options,key=lambda a:a[0])
        test=(out["count"]>0)==side
        out.loc[test,"selected"]=out.two_rates[test]*(1-w)+out[name][test]*w
        meta.append(dict(fold=k,side=side,model=name,weight=w,inner_loss=loss))
    return out.assign(fold=k),meta


def evaluate(x,y,seed):
    runs=[outer(x,y,i,j,k) for k,(i,j) in enumerate(StratifiedKFold(5,shuffle=True,
                   random_state=seed).split(x,y))]
    d=pd.concat([r[0] for r in runs]).sort_index()
    d["y"]=y
    records=[]
    for (fold,side),g in d.groupby(["fold",d["count"]>0]):
        h=g[g.slice==1]
        records.append(dict(seed=seed,fold=fold,side=int(side),rule=g.slice_rule.iloc[0],
                            train_gap=g.train_gap.iloc[0],n=len(h),failures=h.y.sum(),
                            outer_gap=h.y.mean()-g.y.mean()))
    pd.DataFrame(records).to_csv(OUT/f"slices_{seed}.csv",index=False)
    d=d.drop(columns=["slice","slice_rule","train_gap"])
    assert np.array_equal(d.index,np.arange(len(y))) and np.isfinite(d.to_numpy(dtype=float)).all()
    if seed==ln.SEED:
        d.to_csv(OUT/"oof.csv",index_label="row")
        pd.DataFrame([v for r in runs for v in r[1]]).to_csv(OUT/"selection.csv",index=False)
    rows=[]
    for level,subset in [("all",d),("off",d[d["count"]==0]),("on",d[d["count"]>0])]:
        for model in d.columns.drop(["y","count","wear_load","fold"]):
            p=subset[model]
            truth=subset.y
            region_auc=np.mean([roc_auc_score(g.y,g[model]) for _,g in subset.groupby("fold")])
            rows.append(dict(seed=seed,region=level,model=model,loss=log_loss(truth,p),
                  brier=brier_score_loss(truth,p),auc=region_auc,
                  ap=average_precision_score(truth,p),f1=f1_score(truth,p>=.5),
                  changed=((p>=.5)!=(subset.two_rates>=.5)).sum()))
    return rows


def followup(x,y):
    rows=[]
    for seed in SEEDS:
        for k,(i,j) in enumerate(StratifiedKFold(5,shuffle=True,random_state=seed).split(x,y)):
            t=st.rule(x.iloc[i],y[i])
            n,h=ln.bands(st.hs.signals(x,t))
            a=x.iloc[i[n[i]>0]]
            rpm=a.toc_do_quay.quantile(2/3)
            torque=a.momen_xoan.quantile(1/3)
            fast=(x.toc_do_quay>rpm)&(x.momen_xoan<=torque)
            ids=j[n[j]>0]
            rows.append(pd.DataFrame(dict(seed=seed,fold=k,row=ids,y=y[ids],group=h[ids],fast=fast.values[ids],rpm=rpm,torque=torque)))
    df=pd.concat(rows)
    df.to_csv(OUT/"rpm_torque.csv",index=False)


def main(reps=2000):
    OUT.mkdir(exist_ok=True)
    x,y=inputs()
    followup(x,y)
    audit(x,y,reps)
    with parallel_config(backend="loky",inner_max_num_threads=1):
        rows=Parallel(n_jobs=5,verbose=5)(delayed(evaluate)(x,y,s) for s in SEEDS)
    pd.DataFrame([v for r in rows for v in r]).to_csv(OUT/"metrics.csv",index=False)


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()

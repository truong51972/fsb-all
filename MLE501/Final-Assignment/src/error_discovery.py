"""Fold-local discovery and reusable train-only matrices for Model B."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from joblib import Parallel, delayed, parallel_config
from sklearn.cluster import KMeans
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits
import shap_correction as sc

fs, hs, pt = sc.fs, sc.hs, sc.pt
OUT = fs.ROOT / "runs" / "discovery_results"
BLOCKS = ["context","neighbors","slices","behavior","interactions"]


def fingerprint():
    files = [fs.DATA,Path(__file__),*[Path(m.__file__) for m in (sc,fs,hs,pt,sc.st)]]
    h = hashlib.sha256()
    for path in files:
        h.update(path.read_bytes())
    h.update(str((np.__version__,pd.__version__,sklearn.__version__,sc.shap.__version__)).encode())
    return h.hexdigest()


def base(x,y,tr,va):
    d = sc.explain(x,y,tr,va)
    model = ExtraTreesClassifier(n_estimators=32,min_samples_leaf=4,random_state=501,n_jobs=1)
    cols = list(x)+["gap_"+c for c in sc.MECH]
    t = sc.st.rule(x.iloc[tr],y[tr])
    a = np.column_stack([x.iloc[tr],hs.signals(x.iloc[tr],t)])
    model.fit(a,y[tr])
    d["peer"] = model.predict_proba(d[cols].values)[:,1]
    return d.drop(columns=[c for c in d if c.startswith("phi_") or c=="bias"])


def paths(tree,cols,node=0,path=""):
    if tree.children_left[node]==-1:
        return {node:path}
    name = cols[tree.feature[node]]
    cut = tree.threshold[node]
    out = {}
    for op,child in [("<=",tree.children_left[node]),(">",tree.children_right[node])]:
        out.update(paths(tree,cols,child,(path+" & " if path else "")+f"{name}{op}{cut:.6g}"))
    return out


def build(x,y,tr,va,a,ref,log=False):
    assert ref.index.equals(pd.Index(tr)) and a.index.equals(pd.Index(va))
    assert not np.intersect1d(tr,va).size
    t,_ = hs.threshold(y[tr],ref.p)
    err = ((ref.p.to_numpy()>=t)!=y[tr]).astype(int)
    residual = y[tr]-ref.p.to_numpy()
    d = pd.DataFrame(index=va)
    d["p"] = a.p
    d["flag"] = (a.p>=t).astype(int)
    d["cut"] = t
    d["distance"] = a.p-t
    for c in list(x)+["gap_"+k for k in sc.MECH]:
        d["context_"+c] = a[c]
    for c in [c for c in a if c.startswith("sh_")]+["peer"]:
        d["behavior_"+c] = a[c]
    d["behavior_disagreement"] = (a.p-a.peer).abs()
    d["behavior_entropy"] = -a.p*np.log(a.p)-(1-a.p)*np.log1p(-a.p)
    numeric = list(x.columns[:5])+["chenh_nhiet","cong_suat","mon_tai"]
    scaler = StandardScaler().fit(x.iloc[tr][numeric])
    u,v = scaler.transform(x.iloc[tr][numeric]),scaler.transform(x.iloc[va][numeric])
    dist,idx = NearestNeighbors(n_neighbors=64,n_jobs=1).fit(u).kneighbors(v)
    for k in [12,64]:
        j = idx[:,:k]
        d[f"neighbors_radius{k}"] = dist[:,k-1]
        for name,val in [("error",err),("residual",residual),("fail",y[tr])]:
            d[f"neighbors_{name}{k}"] = val[j].mean(axis=1)
        d[f"neighbors_std{k}"] = ref.p.to_numpy()[j].std(axis=1)
    for k in [0,1]:
        d[f"neighbors_class{k}"] = NearestNeighbors(n_neighbors=3).fit(u[y[tr]==k]).kneighbors(v)[0].mean(axis=1)
    km = KMeans(12,n_init=3,random_state=501).fit(u)
    d["slices_cluster_error"] = np.array([err[km.labels_==j].mean() for j in range(12)])[km.predict(v)]
    d["slices_cluster_dist"] = km.transform(v).min(axis=1)
    for c in ["momen_xoan","nhiet_do_quy_trinh","toc_do_quay"]:
        other = [f for f in list(x.columns[:11]) if f!=c]
        reg = ExtraTreesRegressor(n_estimators=16,min_samples_leaf=20,random_state=501)
        reg.fit(ref[other],ref[c])
        d["interactions_dev_"+c] = a[c]-reg.predict(a[other])
    d["interactions_load_heat"] = a.mon_tai/a.chenh_nhiet
    d["interactions_heat_power"] = a.cong_suat/a.chenh_nhiet
    d["interactions_cycles"] = a.toc_do_quay*a.do_mon_dao
    d["interactions_stress"] = a.mon_tai*a.momen_xoan
    d["interactions_close"] = np.sort(a[["gap_"+k for k in sc.MECH]].values,axis=1)[:,-2]
    measures = []
    for side in [0,1]:
        mask = (ref.p.values>=t)==side
        test = d.flag.values==side
        cols = list(ref)
        names = ["slices_leaf","slices_forest","slices_lift"]
        min_leaf = max(25,int(mask.sum()*.035))
        tree = DecisionTreeClassifier(max_depth=4,min_samples_leaf=min_leaf,random_state=501)
        forest = ExtraTreesClassifier(n_estimators=32,min_samples_leaf=min_leaf,random_state=501)
        for model,c in [(tree,names[0]),(forest,names[1])]:
            model.fit(ref.loc[mask,cols],err[mask])
            d.loc[test,c] = model.predict_proba(a.loc[test,cols])[:,1]
        prior = err[mask].mean()
        d.loc[test,names[2]] = d.loc[test,names[0]]/prior
        if log:
            nodes = tree.apply(a[cols])
            for node,rule in paths(tree.tree_,cols).items():
                j = (nodes==node)&test
                rate = tree.tree_.value[node,0,1]/tree.tree_.value[node].sum()
                measures.append(dict(side=side,rule=rule,train_n=tree.tree_.n_node_samples[node],
                    train_rate=rate,train_lift=rate/prior,n=j.sum(),errors=(y[va][j]!=side).sum()))
    assert np.isfinite(d.values).all()
    return d,measures


def pair(x,y,tr,va,log=False):
    # Each training row of B gets its own reference bank excluding its entire fold.
    bank,train = [],[]
    for i,j in sc.split(tr,y,3):
        ref = pd.concat([base(x,y,u,v) for u,v in sc.split(i,y,2)]).loc[i]
        a = base(x,y,i,j)
        bank.append(a)
        train.append(build(x,y,i,j,a,ref)[0])
    ref = pd.concat(bank).loc[tr]
    test,rules = build(x,y,tr,va,base(x,y,tr,va),ref,log)
    return pd.concat(train).loc[tr],test,rules


def cache_dir():
    return OUT/".cache"/fingerprint()


def prepare(x,y,tr,va,k):
    folder = cache_dir()
    for j,(i,v) in enumerate([*sc.split(tr,y,3),(tr,va)]):
        path = folder/f"{k}_{j}.npz"
        if path.exists():
            with np.load(path) as z:
                if (np.array_equal(z["idx"],np.r_[i,v]) and np.isfinite(z["data"]).all()
                    and z["data"].shape==(len(i)+len(v),len(z["cols"]))):
                    continue
        train,test,rules = pair(x,y,i,v,j==3)
        tmp = path.with_suffix(".tmp.npz")
        np.savez(tmp,data=pd.concat([train,test]).to_numpy(),idx=np.r_[i,v],n=len(i),
                 cols=np.array(list(train)),rules=json.dumps(rules,default=lambda n:n.item()))
        tmp.replace(path)


def load(k,j):
    with np.load(cache_dir()/f"{k}_{j}.npz") as z:
        d = pd.DataFrame(z["data"],columns=z["cols"],index=z["idx"])
        n = int(z["n"])
        return d.iloc[:n],d.iloc[n:],json.loads(str(z["rules"]))


def main():
    raw,extra,y,*_ = fs.load()
    x = pt.matrix(raw,extra)
    cache_dir().mkdir(parents=True,exist_ok=True)
    splits = StratifiedKFold(5,shuffle=True,random_state=2026).split(x,y)
    with parallel_config(backend="loky",inner_max_num_threads=1):
        Parallel(n_jobs=5,verbose=5)(delayed(prepare)(x,y,tr,va,k) for k,(tr,va) in enumerate(splits))
    frames,rules = [],[]
    for k in range(5):
        _,d,patterns = load(k,3)
        frames.append(d.assign(fold=k))
        rules.extend(dict(fold=k,**r) for r in patterns)
    a = pd.concat(frames).sort_index()
    assert np.array_equal(a.index,np.arange(len(y)))
    old = pd.read_csv(hs.OUT/"oof.csv")
    np.testing.assert_array_equal(old.hgb_tuned,a.flag)
    a["target"] = y
    a["error"] = (a.flag!=y).astype(int)
    a["residual"] = y-a.p
    a["loss"] = a.residual**2
    a["outcome"] = np.select([(a.flag==1)&(y==1),a.flag==1,y==1],["TP","FP","FN"],default="TN")
    a.to_csv(OUT/"dataset_A.csv",index_label="row")
    pd.DataFrame(rules).to_csv(OUT/"patterns.csv",index=False)
    (OUT/"fingerprint.txt").write_text(fingerprint())


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()

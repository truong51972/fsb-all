"""Exhaustive block screen, model grids, and cascade selection inside each outer fold."""
import numpy as np
import pandas as pd
from sklearn.ensemble import (HistGradientBoostingClassifier,HistGradientBoostingRegressor,
                              ExtraTreesClassifier,RandomForestClassifier)
from sklearn.linear_model import LogisticRegression,Ridge
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import LinearSVC
from sklearn.metrics import average_precision_score
import scipy.special as special
from joblib import Parallel, delayed, parallel_config
from threadpoolctl import threadpool_limits
import error_discovery as ed

OUT = ed.OUT
TASKS = ["B1","B2","B3","B4"]
CONFIGS = {"lr":[.05,1],"tree":[3,6],"extra":[10,40],"rf":[10,40],
           "hgb":[5,15],"knn":[50,150],"svm":[.01,.1]}
CONFIGS.update({k:[3,6] for k in ("cat","lgb","xgb")})
REG = {"ridge":[10,100],"hgb_reg":[5,15],"cat_reg":[3,6],"lgb_reg":[3,6],"xgb_reg":[3,6]}


def cols(frame,mask):
    prefixes = tuple(name+"_" for i,name in enumerate(ed.BLOCKS) if mask & (1<<i))
    return ["p","flag","distance"]+[c for c in frame if c.startswith(prefixes)]


def estimator(name,param):
    seeds = dict(random_state=501)
    reg = name.endswith("_reg")
    if name.startswith("cat"):
        from catboost import CatBoostClassifier, CatBoostRegressor
        cls = CatBoostRegressor if reg else CatBoostClassifier
        return cls(iterations=45,depth=param,learning_rate=.1,thread_count=1,
                   allow_writing_files=False,verbose=False,random_seed=501)
    if name.startswith("xgb"):
        from xgboost import XGBClassifier, XGBRegressor
        cls = XGBRegressor if reg else XGBClassifier
        return cls(n_estimators=45,max_depth=param,learning_rate=.1,n_jobs=1,**seeds)
    if name.startswith("lgb"):
        from lightgbm import LGBMClassifier, LGBMRegressor
        cls = LGBMRegressor if reg else LGBMClassifier
        return cls(n_estimators=45,max_depth=param,learning_rate=.1,n_jobs=1,
                   verbosity=-1,force_col_wise=True,**seeds)
    if name=="lr":
        return make_pipeline(StandardScaler(),LogisticRegression(C=param,max_iter=400))
    if name=="ridge":
        return make_pipeline(StandardScaler(),Ridge(alpha=param))
    if name=="svm":
        return make_pipeline(StandardScaler(),LinearSVC(C=param,dual=False,**seeds))
    if name=="knn":
        return make_pipeline(StandardScaler(),KNeighborsClassifier(n_neighbors=param,n_jobs=1,algorithm="brute"))
    if name=="tree":
        return DecisionTreeClassifier(max_depth=param,min_samples_leaf=20,**seeds)
    if name in ("rf","extra"):
        cls = RandomForestClassifier if name=="rf" else ExtraTreesClassifier
        return cls(n_estimators=32,min_samples_leaf=param,max_depth=10,n_jobs=1,**seeds)
    cls = HistGradientBoostingRegressor if name=="hgb_reg" else HistGradientBoostingClassifier
    return cls(max_iter=36,max_leaf_nodes=param,l2_regularization=2,early_stopping=False,**seeds)


def region(d):
    # High relative risk within A's positive and negative decisions.
    return (d.slices_lift>=1.25)|(d.behavior_disagreement>=.25)


def predict(train,val,y,task,mask,name,param):
    keys = cols(train,mask)
    a,b = train,val
    if task=="B3":
        a,b = train[region(train)],val[region(val)]
    target = y[a.index]
    if task=="B1":
        target = (target!=a.flag.values).astype(int)
    elif task=="B2":
        target = target-a.p.values
    p = val.p.to_numpy().copy()
    if len(b)==0 or np.unique(target).size<2:
        return val.flag.to_numpy().copy() if task=="B3" else p
    model = estimator(name,param).fit(a[keys],target)
    data = b[keys]
    if task=="B2":
        return np.clip(p+model.predict(data),0,1)
    v = special.expit(model.decision_function(data)) if name=="svm" else model.predict_proba(data)[:,1]
    if task=="B1":
        return np.where(val.flag.values==1,1-v,v)
    if task=="B3":
        # Keep all decisions outside the chosen region unchanged.
        p = val.flag.to_numpy().copy()
        p[region(val)] = v
        return p
    return v


def policy(truth,base,score,task):
    best = None
    for weight in ([1.] if task=="B3" else [1.,.7,.4]):
        mix = base*(1-weight)+weight*score
        cut,q = ed.hs.threshold(truth,mix)
        if best is None or q>best[0]:
            best = (q,cut,weight)
    return best


def search(k,y):
    folds = [ed.load(k,j)[:2] for j in range(3)]
    train,test,_ = ed.load(k,3)
    val = pd.concat([b for a,b in folds])
    assert val.index.is_unique and set(val.index)==set(train.index)
    for a,b in folds:
        assert set(a.index).isdisjoint(b.index) and set(a.index).isdisjoint(test.index)
    truth = y[val.index]
    rows = []
    def trial(task,mask,name,param,stage):
        score = np.concatenate([predict(a,b,y,task,mask,name,param) for a,b in folds])
        q,cut,w = policy(truth,val.p.values,score,task)
        target = truth!=val.flag.values
        errscore = np.where(val.flag.values==1,1-score,score)
        rows.append(dict(fold=k,task=task,mask=mask,stage=stage,model=name,param=param,
                    f1=q,cut=cut,weight=w,ap=average_precision_score(truth,score),
                    error_ap=average_precision_score(target,errscore),features=len(cols(train,mask))))
    for mask in range(32):
        for task in TASKS:
            name,param = ("ridge",10) if task=="B2" else ("lr",.05)
            trial(task,mask,name,param,"screen")
    screen = pd.DataFrame(rows)
    candidates = {}
    for task in TASKS:
        g = screen[screen.task==task]
        secondary = "error_ap" if task=="B1" else "ap"
        top = int(g.sort_values(["f1",secondary],ascending=False).iloc[0]["mask"])
        alt = int(g.sort_values(secondary,ascending=False).iloc[0]["mask"])
        masks = list(dict.fromkeys([top,alt,31,0]))
        for mask in masks:
            for name,params in (REG if task=="B2" else CONFIGS).items():
                for param in params:
                    if (name,param) in [("lr",.05),("ridge",10)]:
                        continue
                    trial(task,mask,name,param,"grid")
        candidates[task] = max([r for r in rows if r["task"]==task],
                               key=lambda r:(r["f1"],r[secondary],-r["features"]))
    pick = max(candidates,key=lambda c:candidates[c]["f1"])
    baseline = ed.hs.metrics(truth,val.flag.values)["f1"]
    pred = pd.DataFrame({"fold":k,"A":test.flag.astype(int),"region":region(test).astype(int)},index=test.index)
    for task,r in candidates.items():
        r["chosen"] = True
        r["pipeline"] = task==pick
        score = predict(train,test,y,task,r["mask"],r["model"],r["param"])
        mix = test.p.values*(1-r["weight"])+score*r["weight"]
        pred[task] = (mix>=r["cut"]).astype(int)
        pred["score_"+task] = mix
    pred["selected"] = pred[pick]
    pred["guarded"] = pred[pick] if candidates[pick]["f1"]>=baseline+.002 else pred.A
    frame = pd.DataFrame(rows)
    frame["inner_A"] = baseline
    for c in ["chosen","pipeline"]:
        frame[c] = frame[c].eq(True)
    return frame,pred


def main():
    if not (OUT/"fingerprint.txt").exists() or (OUT/"fingerprint.txt").read_text()!=ed.fingerprint():
        ed.main()
    y = ed.fs.load()[2]
    with parallel_config(backend="loky",inner_max_num_threads=1):
        runs = Parallel(n_jobs=5,verbose=5)(delayed(search)(k,y) for k in range(5))
    grid = pd.concat([r[0] for r in runs])
    pred = pd.concat([r[1] for r in runs]).sort_index()
    assert np.array_equal(pred.index,np.arange(len(y))) and np.isfinite(pred.values).all()
    grid.to_csv(OUT/"search.csv",index=False)
    pred.to_csv(OUT/"predictions.csv",index_label="row")
    rows = []
    for c in ["A",*TASKS,"selected","guarded"]:
        p = pred[c]
        row = dict(method=c,**ed.hs.metrics(y,p))
        for label,old,new in [("FP",1,0),("FN",0,1)]:
            row["fixed_"+label] = ((pred.A==old)&(p==new)&(y==new)).sum()
            row["new_"+label] = ((pred.A==new)&(p==old)&(y==new)).sum()
        for k in range(5):
            m = pred.fold==k
            row[f"fold_{k}"] = ed.hs.metrics(y[m],p[m])["f1"]
        rows.append(row)
    result = pd.DataFrame(rows).set_index("method")
    f = result.filter(regex="^fold_")
    result["wins"] = f.gt(f.loc["A"]).sum(axis=1)
    result["pass_gate"] = (result.f1>result.loc["A","f1"])&(result.FN<=result.loc["A","FN"])&(result.wins>=4)
    result.to_csv(OUT/"comparison.csv")
    print(result.to_string())


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()

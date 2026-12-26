"""Fixed Model A and comparison variants from experiment 09, evaluated on line B."""
import hashlib
import numpy as np
import pandas as pd
from sklearn.metrics import (precision_recall_curve, auc, average_precision_score,
                             roc_auc_score, f1_score, confusion_matrix)
from sklearn.model_selection import StratifiedKFold
from joblib import Parallel, delayed, parallel_config
from threadpoolctl import threadpool_limits
import three_directions as td

OUT = td.st.fs.ROOT / "runs" / "benchmark_B"
TEST = td.st.fs.DATA.with_name("test.csv")
PRIMARY = "A"


def fingerprint(frame):
    return hashlib.sha256(frame.to_csv(index=False).encode()).hexdigest()


def freeze():
    OUT.mkdir(exist_ok=True)
    a = pd.read_csv(td.st.fs.DATA)
    y = a.pop("hong_hoc").to_numpy()
    b = pd.read_csv(TEST,usecols=list(a.columns))
    assert a.columns.equals(b.columns) and not b.isna().any().any()
    x = td.st.pt.matrix(*td.st.fs.design(pd.concat([a,b],ignore_index=True)))
    tr = np.arange(len(a))
    va = np.arange(len(a),len(x))
    cv = StratifiedKFold(3,shuffle=True,random_state=501)
    with parallel_config(backend="loky",inner_max_num_threads=1):
        pieces = Parallel(n_jobs=3)(delayed(td.fit)(x,y,i,j) for i,j in cv.split(a,y))
    inner = pd.concat([r[0] for r in pieces]).sort_index()
    assert np.array_equal(inner.index,tr)
    cuts = {c:td.st.hs.threshold(y,inner[c])[0] for c in td.KEYS+["formula"]}
    grid = np.r_[0,np.arange(-10,11)[np.arange(-10,11)!=0]/1000]
    cuts["offset"] = grid[np.argmax([f1_score(y,inner.margin>t) for t in grid])]
    with threadpool_limits(limits=1):
        scores = td.fit(x,y,tr,va)[0]
        t = td.st.rule(x.iloc[tr],y)
        gaps = td.st.hs.signals(x,t)
        hit = gaps.max(axis=1)>0
        mat = np.column_stack([x,gaps,gaps>0,td.edge_features(gaps)])
        for leaf in (5,12,25,50):
            scores[f"flip_{leaf}"] = td.reverse(mat,y,len(tr),hit,leaf)[0]
    assert np.array_equal(scores.index,va)
    scores = scores.reset_index(drop=True)
    assert np.isfinite(scores.to_numpy()).all()
    scores["offset"] = scores.pop("margin")
    cuts.update({c:.5 for c in scores if c not in cuts})
    policy = pd.DataFrame({"cut":cuts})
    policy["primary"] = policy.index==PRIMARY
    policy.to_csv(OUT/"policy.csv",index_label="method")
    scores.to_csv(OUT/"scores.csv",index_label="row")
    pred = scores.ge(policy.cut,axis="columns").astype(int)
    pred["offset"] = (scores.offset>cuts["offset"]).astype(int)
    pred.to_csv(OUT/"predictions.csv",index_label="row")
    (OUT/"input.sha256").write_text(fingerprint(b))
    return policy


def evaluate():
    b = pd.read_csv(TEST)
    y = b.pop("hong_hoc").to_numpy()
    assert fingerprint(b)==(OUT/"input.sha256").read_text()
    pred = pd.read_csv(OUT/"predictions.csv",index_col="row")
    scores = pd.read_csv(OUT/"scores.csv",index_col="row")
    cuts = pd.read_csv(OUT/"policy.csv",index_col="method").cut
    assert set(y)=={0,1} and np.array_equal(pred.index,np.arange(len(y))) and scores.index.equals(pred.index)
    rows=[]
    for c,p in pred.items():
        s=scores[c]
        np.testing.assert_array_equal(p,s>cuts[c] if c=="offset" else s>=cuts[c])
        tn,fp,fn,tp=confusion_matrix(y,p).ravel()
        row=dict(method=c,threshold=cuts[c],**td.st.hs.metrics(y,p),TN=tn,
                 accuracy=(tp+tn)/len(y),changed=(pred[PRIMARY]!=p).sum())
        if c in td.KEYS+["formula","offset"]:
            pr,rc,_=precision_recall_curve(y,s)
            row.update(roc_auc=roc_auc_score(y,s),pr_auc=auc(rc,pr),ap=average_precision_score(y,s))
        rows.append(row)
    results=pd.DataFrame(rows).set_index("method")
    results.to_csv(OUT/"metrics.csv")
    p=pred[PRIMARY].values
    report=pd.DataFrame(dict(row=pred.index,score=scores[PRIMARY],prediction=p,actual=y,
                        outcome=np.select([(p==1)&(y==1),p==1,y==1],["TP","FP","FN"],default="TN")))
    report.to_csv(OUT/"model_A.csv",index=False)
    return results


if __name__=="__main__":
    print(freeze(),flush=True)
    print(evaluate().round(6).to_string())

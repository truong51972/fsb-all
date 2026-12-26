"""Fit the frozen Model A policy from raw inputs using only line A."""
from importlib.metadata import version

import mlflow
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import FixedThresholdClassifier, StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline

import hybrid_stability as st


class PhysicalFeatures(TransformerMixin, BaseEstimator):
    """Fit all supervised boundaries within each training fold."""

    def fit(self, X, y):
        self.columns_ = list(X.columns)
        self.limits_ = st.rule(self.matrix(X), np.asarray(y))
        return self

    def matrix(self, X):
        return st.pt.matrix(*st.fs.design(X[self.columns_]))

    def transform(self, X):
        frame = self.matrix(X)
        margins = st.hs.signals(frame, self.limits_)
        return np.column_stack([frame, margins, margins > 0])


def fit_policy(X, y):
    model = make_pipeline(PhysicalFeatures(), HistGradientBoostingClassifier(**st.fs.PARAMS))
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=501)
    scores = cross_val_predict(model, X, y, cv=cv, method="predict_proba")[:, 1]
    cut, _ = st.hs.threshold(y, scores)
    return FixedThresholdClassifier(model, threshold=float(cut), response_method="predict_proba").fit(X, y)


def log_policy():
    X = pd.read_csv(st.fs.DATA)
    y = X.pop("hong_hoc").to_numpy()
    policy = fit_policy(X, y)
    mlflow.log_params({**st.fs.PARAMS, "threshold":policy.threshold, "inner_folds":3})
    info = mlflow.sklearn.log_model(
        policy, name="maintenance-hgb", serialization_format="cloudpickle",
        code_paths=[str(st.fs.ROOT/"src"/(f+".py")) for f in ("final_model","feature_search","physical_thresholds","hybrid_search","hybrid_stability")],
        signature=mlflow.models.infer_signature(X, policy.predict(X)),
        pip_requirements=[f"{p}=={version(p)}" for p in
                          ("scikit-learn", "numpy", "pandas", "scipy", "cloudpickle", "joblib", "threadpoolctl")])
    mlflow.set_tag("model_uri", info.model_uri)
    loaded = mlflow.sklearn.load_model(info.model_uri)
    np.testing.assert_array_equal(loaded.predict(X), policy.predict(X))
    print("Model", info.model_uri, "threshold", policy.threshold, flush=True)
    return info.model_uri



def verify_policy(tables):
    runs = mlflow.search_runs(experiment_names=["MLE501"],
        filter_string="tags.mlflow.runName = 'final_hgb' AND attributes.status = 'FINISHED'",
        order_by=["start_time DESC"], max_results=1)
    if runs.empty:
        raise RuntimeError("Run final_hgb before assessment")
    ref = runs.iloc[0]
    if ref["params.train.csv"] != mlflow.get_run(mlflow.active_run().info.run_id).data.params["train.csv"]:
        raise ValueError("Training set changed")
    model = mlflow.sklearn.load_model(ref["tags.model_uri"])
    X = pd.read_csv(st.fs.DATA.with_name("test.csv"), usecols=lambda c:c!="hong_hoc")
    expected = pd.read_csv(tables / "model_A.csv")
    np.testing.assert_allclose(model.predict_proba(X)[:,1], expected.score, atol=1e-12)
    np.testing.assert_array_equal(model.predict(X), expected.prediction)
    mlflow.set_tags({"refit_run":ref.run_id,"model_uri":ref["tags.model_uri"]})
    mlflow.log_metric("verified_rows",len(X))

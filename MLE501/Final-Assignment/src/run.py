"""Run the research notebooks through Papermill and local MLflow Tracking."""
import argparse
from hashlib import sha256
import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
os.environ["MLFLOW_DISABLE_AGENT_HINT"] = "1"
os.environ["MLFLOW_ENABLE_TELEMETRY"] = "false"

import mlflow
import pandas as pd
import papermill as pm

ROOT = Path(__file__).resolve().parents[1]
TABLES = dict(v1a_features="feature", v1b_thresholds="threshold", v2_hybrid="hybrid",
              v3_specialists="specialist", v4a_shap="correction", v4b_error_analysis="discovery",
              v4c_cascade="discovery", v5a_noise="noise", v5b_interactions="interaction",
              v6_symbolic="direction", assessment="benchmark_B", v7_transfer="transfer")
EXPERIMENT = "MLE501"


def connect():
    mlflow.set_tracking_uri(f"sqlite:///{ROOT / 'mlflow.db'}")
    if mlflow.get_experiment_by_name(EXPERIMENT) is None:
        mlflow.create_experiment(EXPERIMENT, artifact_location=(ROOT / "mlruns").as_uri())
    mlflow.set_experiment(EXPERIMENT)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def stage(name, work):
    shutil.copytree(ROOT / "src", work / "src", ignore=shutil.ignore_patterns("__pycache__"))
    (work / "data").mkdir()
    shutil.copy(ROOT / "data/train.csv", work / "data")
    if name == "assessment":
        shutil.copy(ROOT / "data/test.csv", work / "data")
    elif name in {"v1b_thresholds", "v2_hybrid", "v7_transfer"}:
        pd.read_csv(ROOT / "data/test.csv", usecols=lambda c: c != "hong_hoc").to_csv(
            work / "data/test.csv", index=False)
    out = work / "runs"
    out.mkdir()
    if name == "v4c_cascade":
        shutil.copytree(ROOT / "runs/discovery_results", out / "discovery_results")
    inputs = []
    if name == "v1b_thresholds":
        inputs.append("feature_results/ranking.csv")
    if name.startswith(("v3", "v4", "v5a", "v6", "v7")):
        inputs.append("hybrid_results/oof.csv")
    for rel in inputs:
        (out / rel).parent.mkdir(exist_ok=True)
        shutil.copy(ROOT / "runs" / rel, out / rel)
    return out


def protocol(name):
    if name.startswith("v1"):
        return "validation-A"
    return {"v4b_error_analysis":"diagnostic-A", "v5b_interactions":"mean-5-seeds-A",
            "v6_symbolic":"mean-3-seeds-A", "v7_transfer":"post-assessment-A",
            "assessment":"benchmark-B", "final_hgb":"refit-A"}.get(name, "OOF-A-2026")


def run(name):
    if name == "final_hgb":
        from final_model import log_policy
        with mlflow.start_run(run_name=name, tags={"stage":"refit","protocol":protocol(name)}):
            mlflow.log_params({"train.csv":digest(ROOT/"data/train.csv"),"lock_sha256":digest(ROOT/"uv.lock")})
            mlflow.log_artifact(str(ROOT/"uv.lock"))
            log_policy()
        return
    book = ROOT / ("notebooks" if name == "assessment" else "experiments") / f"{name}.ipynb"
    folder = TABLES[name] + ("" if name == "assessment" else "_results")
    runs = ROOT / "runs"
    runs.mkdir(exist_ok=True)
    with mlflow.start_run(run_name=name) as active, TemporaryDirectory(dir=runs) as tmp:
        work = Path(tmp)
        out = stage(name, work)
        mlflow.set_tags({"stage": {"assessment":"assessment", "v7_transfer":"post-assessment"}.get(name, "development"),
                         "notebook": book.name, "protocol":protocol(name)})
        mlflow.log_params({"python":sys.version.split()[0], "lock_sha256":digest(ROOT/"uv.lock"),
                           **{p.name:digest(p) for p in (work/"data").glob("*.csv")}})
        mlflow.log_params({f"input_{f.stem}":digest(f) for f in out.glob("*/*.csv")
                           if f.name in ("ranking.csv", "oof.csv", "dataset_A.csv")})
        mlflow.log_artifacts(str(work/"src"), "src")
        mlflow.log_artifact(str(ROOT/"uv.lock"))
        pm.execute_notebook(str(book), str(work/book.name), parameters={"rebuild":True},
                            kernel_name="python3", cwd=str(work), log_output=True, progress_bar=False)
        tables = out / folder
        from log_metrics import record
        record(name, tables)
        if name == "assessment":
            from final_model import verify_policy
            verify_policy(tables)
        mlflow.log_artifact(str(work/book.name))
        for file in sorted(tables.iterdir()):
            if file.is_file():
                mlflow.log_artifact(str(file), "tables")
        dest = runs / folder
        if dest.exists():
            dest.rename(work/"previous")
        try:
            tables.rename(dest)
        except OSError:
            if (work/"previous").exists():
                (work/"previous").rename(dest)
            raise
        print(name, active.info.run_id, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="+", choices=[*TABLES,"final_hgb","all"])
    args = parser.parse_args()
    connect()
    names = args.names
    if names == ["all"]:
        names = list(TABLES)
        names.insert(names.index("assessment"), "final_hgb")
    elif "all" in names:
        parser.error("Use all alone")
    for notebook in names:
        run(notebook)
    if args.names == ["all"]:
        from tracking import export
        export()

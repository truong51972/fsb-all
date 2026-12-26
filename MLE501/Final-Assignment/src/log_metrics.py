"""Log only prespecified comparisons, keeping fold fits out of the tracking UI."""
import mlflow
import pandas as pd


def record(name, folder):
    def read(table):
        return pd.read_csv(folder / (table + ".csv"))

    if name.startswith("v1"):
        frame = read("validation").query("model == 'HGB'")
        if name == "v1a_features":
            frame = frame.query("mask == 7")
        else:
            frame = frame[frame.blocks == "power+cooling+wear+load"]
    elif name == "v2_hybrid":
        frame = read("metrics").query("split == 'pooled' and method == 'hgb_tuned'")
    elif name == "v4b_error_analysis":
        frame = read("patterns")
        mlflow.log_metrics({"patterns":len(frame), "errors":int(frame.errors.sum())})
        return
    elif name == "v5b_interactions":
        frame = read("metrics").query("region == 'all' and model == 'quadratic'")
    elif name == "v7_transfer":
        frame = read("metrics").query("split == 'pooled' and method == 'entropy'")
    elif name == "assessment":
        frame = read("metrics").query("method == 'A'")
    else:
        target = {"v3_specialists":"stack_hgb", "v4a_shap":"shap", "v4c_cascade":"selected",
                  "v5a_noise":"quarter", "v6_symbolic":"symbol"}[name]
        frame = read("weighting" if name == "v5a_noise" else "comparison")
        frame = frame[frame.method == target]
    if frame.empty:
        raise ValueError(f"No metrics for {name}")
    columns = frame.columns.intersection(["f1","precision","recall","TP","FP","FN","ap","loss","threshold"])
    mlflow.log_metrics(frame[columns].mean().dropna().to_dict())
    mlflow.log_param("method", frame.iloc[0].get("method",frame.iloc[0].get("model")))
    if "seed" in frame:
        mlflow.log_param("seeds", frame.seed.tolist())
        mlflow.log_metrics({f"f1_seed_{row.seed}":row.f1 for row in frame.itertuples()})

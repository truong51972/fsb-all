"""Reconstruct development comparisons from saved predictions. No fitting or B labels."""
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]


def paired(y, base, candidate):
    for col in (y, base, candidate):
        if not col.index.equals(y.index) or not col.index.is_unique or not col.isin([0, 1]).all():
            raise ValueError("Expected aligned binary decisions with unique row keys")
    wrong = base.ne(y)
    changed = base.ne(candidate)
    return dict(fixed=(changed & wrong).sum(), broken=(changed & ~wrong).sum())


def build(root=ROOT):
    runs = root / "runs"
    plan = pd.read_csv(root / "configs/experiments.csv").set_index("experiment_id")
    if not plan.index.is_unique:
        raise ValueError("Duplicate experiment ID")
    for version in plan.index:
        visited = set()
        while pd.notna(version):
            if version in visited or version not in plan.index:
                raise ValueError(f"Invalid experiment lineage at {version}")
            visited.add(version)
            version = plan.at[version, "parent_id"]
    y = pd.read_csv(root / "data/train.csv").hong_hoc
    rows = []
    for folder, key, old, new in [
        ("feature", "mask", 0, 7),
        ("threshold", "blocks", "base", "power+cooling+wear+load"),
    ]:
        file = runs / f"{folder}_results/validation.csv"
        frame = pd.read_csv(file).query("model == 'HGB'").set_index(key)
        if not frame.index.is_unique:
            raise ValueError("Duplicate HGB candidate")
        rows.append(dict(experiment_id="v1", protocol="validation", method=folder,
                         baseline=str(old), candidate=str(new), f1=frame.at[new, "f1"],
                         delta_f1=frame.at[new, "f1"] - frame.at[old, "f1"],
                         source=str(file.relative_to(root))))

    def compare(version, path, baseline, methods, seed=2026, protocol="OOF"):
        frame = pd.read_csv(runs / path)
        if path == "correction_results/predictions.csv":
            info = pd.read_csv(runs / "correction_results/explanations.csv", usecols=["row", "fold", "p", "cut"])
            frame = frame.merge(info, on="row", how="outer", validate="one_to_one")
            if not frame.base.eq(frame.p.ge(frame.cut)).all():
                raise ValueError("SHAP decisions differ from recorded thresholds")
        if version == "v7":
            frame = frame[frame.split.astype(str).isin(list("01234"))]
        frame = frame.set_index("row").sort_index()
        if not frame.index.equals(y.index):
            raise ValueError(f"Missing or unexpected rows in {path}")
        fold = next((k for k in ["fold", "split"] if k in frame), None)
        if not fold:
            raise ValueError(f"Missing fold IDs in {path}")
        for k, (_, idx) in enumerate(StratifiedKFold(5, shuffle=True, random_state=seed).split(y, y)):
            if not frame[fold].iloc[idx].astype(int).eq(k).all():
                raise ValueError(f"Unexpected fold in {path}")
        if version == "v3":
            frame["A"] = reference
        if version != "v2" and seed == 2026 and not frame[baseline].eq(reference).all():
            raise ValueError(f"Model A mismatch in {path}")
        def counts(p):
            tp = (p * y).sum()
            return dict(f1=2 * tp / (p.sum() + y.sum()), precision=tp / p.sum() if p.sum() else 0,
                        recall=tp / y.sum(), FP=p.sum()-tp, FN=y.sum()-tp)
        for name in methods:
            errors = paired(y, frame[baseline], frame[name])
            values = counts(frame[name])
            rows.append(dict(experiment_id=version, protocol=protocol, seed=seed, method=name,
                             baseline=baseline, candidate=name, source=f"runs/{path}",
                             delta_f1=values["f1"]-counts(frame[baseline])["f1"], **errors, **values))
        return frame

    hybrid = compare("v2", "hybrid_results/oof.csv", "ordered_tuned", ["hgb_tuned"])
    reference = hybrid.hgb_tuned
    compare("v3", "specialist_results/predictions.csv", "A", ["stack_hgb", "selected"])
    compare("v4", "correction_results/predictions.csv", "base", ["raw", "shap"])
    compare("v4", "discovery_results/predictions.csv", "A", ["selected", "guarded"])
    compare("v5", "noise_results/weight_predictions.csv", "A", ["quarter", "selected"])
    for seed in (501, 730, 2026):
        compare("v6", f"direction_results/predictions_{seed}.csv", "A", ["symbol", "edge", "latent"], seed)
    compare("v7", "transfer_results/predictions.csv", "A", ["ratio", "entropy"], protocol="post-benchmark")
    if {row["experiment_id"] for row in rows} != set(plan.index):
        raise ValueError("Experiment definitions and results differ")
    return pd.DataFrame(rows).join(plan, on="experiment_id").astype(
        {key: "Int64" for key in ["seed", "fixed", "broken", "FP", "FN"]}
    )


def export():
    registry = build()
    dest = ROOT / "runs/registry.csv"
    tmp = dest.with_suffix(".tmp")
    registry.to_csv(tmp, index=False)
    tmp.replace(dest)


if __name__ == "__main__":
    export()

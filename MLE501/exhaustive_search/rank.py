"""The inner folds use only OOF records inside the corresponding outer training set."""

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from .data import windows
from .features import BASE, FeatureBank, blocks, encode
from .metrics import screen_metrics


def splits(dev):
    periods = windows(dev)
    result = {"dev": periods[1:]}
    for k, (learn, _) in enumerate(periods[1:], 1):
        # Exclude the last 14 days of the preceding validation period.
        result[f"inner{k}"] = [(tr, va[va <= learn[-1]]) for tr, va in periods[:k]]
        assert all(len(v) and v[-1] <= learn[-1] for _, v in result[f"inner{k}"])
    return result


def summarize(path, targets):
    cache = path.with_suffix(".stats")
    if cache.exists():
        return np.load(cache)
    p = np.load(path, mmap_mode="r")
    stats = []
    for row in p:
        values = []
        for name, ys in targets.items():
            group = row[1:] if name == "dev" else row[: len(ys)]
            values.extend(screen_metrics(ys, [v[: len(y)] for v, y in zip(group, ys)]))
        stats.append(values)
    with cache.with_suffix(".part").open("wb") as f:
        np.save(f, np.array(stats))
    cache.with_suffix(".part").replace(cache)
    return np.array(stats)


def rankings(dev, shards, jobs=6):
    groups = splits(dev)
    targets = {k: [dev.is_bom.values[va] for _, va in s] for k, s in groups.items()}
    values = Parallel(n_jobs=jobs)(delayed(summarize)(p, targets) for p, _ in shards)
    data = np.concatenate(values)
    configs = [cfg for _, cs in shards for cfg in cs]
    result = {}
    start = 0
    for key, sp in groups.items():
        cols = ["auc_cv", "sd", "cost", "threshold", "cost_7", "cost_even"] + [
            f"fold{i + 1}" for i in range(len(sp))
        ]
        table = pd.DataFrame(data[:, start : start + len(cols)], columns=cols)
        start += len(cols)
        table["id"] = [encode(c) for c in configs]
        bank = FeatureBank().fit(dev.iloc[sp[-1][0]])
        sizes = {k: len(v) for k, v in bank.indices_.items()}
        table["features"] = [sum(sizes[k] for k in blocks(c)) for c in configs]
        result[key] = table
    return result


def pareto(df):
    ordered = df.sort_values(["auc_cv", "cost"], ascending=[False, True])
    best = ordered.groupby("auc_cv", sort=False).cost.min().astype(float)
    prior = best.cummin().shift(fill_value=np.inf)
    return ordered.loc[
        (ordered.cost == ordered.auc_cv.map(best))
        & (ordered.cost < ordered.auc_cv.map(prior))
    ]


def shortlist(df):
    top = df.nlargest(12, "auc_cv")
    contenders = df[df.auc_cv >= top.auc_cv.max() - 0.002]
    frontier = pareto(df)
    ids = [
        "M00000000000000",
        *top.id,
        *df.nsmallest(4, "cost").id,
        *contenders.nsmallest(4, "sd").id,
        *contenders.nsmallest(4, "features").id,
        *frontier.iloc[
            np.linspace(0, len(frontier) - 1, min(6, len(frontier)), dtype=int)
        ].id,
    ]
    return list(dict.fromkeys(ids))


def representatives(df):
    """Reserve the baseline and select five distinct roles on the current screen."""
    baseline = encode(BASE)
    if not df.id.is_unique or baseline not in set(df.id) or len(df) < 6:
        raise ValueError(
            "Expected unique datasets including the baseline and five alternatives"
        )
    ordered = df.sort_values(
        ["auc_cv", "cost", "features", "id"], ascending=[False, True, True, True]
    )
    near = ordered[ordered.auc_cv >= ordered.auc_cv.max() - 0.002]
    front = pareto(ordered).copy()

    # Euclidean distance to the ideal point, each axis scaled by its Pareto range.
    def gap(s):
        return (s.max() - s) / (s.max() - s.min() or 1)

    front["distance"] = np.hypot(gap(front.auc_cv), gap(-front.cost))
    chosen = {"baseline": baseline}
    for role, pool, col in [
        ("auc", ordered, None),
        ("cost", ordered, "cost"),
        ("stable", near, "sd"),
        ("simple", near, "features"),
        ("pareto", front, "distance"),
    ]:
        available = pool[~pool.id.isin(chosen.values())]
        if available.empty:
            raise ValueError(f"No distinct eligible candidate for {role}")
        if col:
            available = available.sort_values(col, kind="stable")
        chosen[role] = available.id.iloc[0]
    result = ordered.set_index("id").loc[list(chosen.values())].reset_index()
    result.insert(0, "role", list(chosen))
    result["pareto_distance"] = result.id.map(front.set_index("id").distance)
    return result

"""Temporal grid search. Cache all 35 settings per dataset, never labels from holdout."""

import hashlib
import json
import os
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from threadpoolctl import threadpool_limits

from .data import windows
from .features import BASE, decode, describe, encode, estimator, pipeline
from .metrics import fast_auc, measure, optimal
from .rank import pareto, rankings, representatives, shortlist, splits
from .screen import fingerprint, matrices, run

GRID = list(
    product([0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0], [0.0, 0.25, 0.5, 0.75, 1.0])
)
OUT = Path("results")
BASE_ID = encode(BASE)


def grid_one(key, data, path, settings=GRID):
    """Shared feature transformations, independent fits. Atomic checkpoint by dataset."""
    if path is not None and path.exists():
        return json.loads(path.read_text())
    with threadpool_limits(1):
        arrays = []
        for x, y, v, f, target in data:
            cols = f.indices(decode(key))
            arrays.append(
                (
                    np.ascontiguousarray(x[cols].T),
                    y,
                    np.ascontiguousarray(v[cols].T),
                    target,
                )
            )
        truth = np.concatenate([a[3] for a in arrays])
        rows = []
        for C, r in settings:
            aucs, probs, nz = [], [], []
            for x, y, v, label in arrays:
                m = estimator(C, r).fit(x, y)
                if m.n_iter_[0] >= m.max_iter:
                    raise RuntimeError(f"No convergence: {key}, C={C}, L1={r}")
                p = m.predict_proba(v)[:, 1]
                probs.append(p)
                aucs.append(fast_auc(label, p))
                nz.append(int(np.count_nonzero(abs(m.coef_) > 1e-8)))
            prob = np.concatenate(probs)
            t = optimal(truth, prob)
            rows.append(
                dict(
                    id=key,
                    C=C,
                    l1=r,
                    features=x.shape[1],
                    nonzero=float(np.mean(nz)),
                    auc_cv=float(np.mean(aucs)),
                    sd=float(np.std(aucs)),
                    **{f"fold{i + 1}": a for i, a in enumerate(aucs)},
                    **measure(truth, prob, t),
                )
            )
    if path is not None:
        tmp = path.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps(rows))
        tmp.replace(path)
    return rows


def grid_data(dev, mats, stage):
    sp = splits(dev)[stage]
    offset = int(stage == "dev")
    return [
        (x, y, v[:, : len(va)], bank, dev.is_bom.values[va])
        for (x, y, v, bank), (_, va) in zip(mats[offset:], sp)
    ]


def order(df):
    return df.sort_values(
        ["auc_cv", "cost", "features", "id", "C", "l1"],
        ascending=[False, True, True, True, True, True],
    )


def grid_search(ids, data, stage, jobs=8, keep_all=True):
    version = hashlib.sha256(
        b"".join(
            Path(__file__).with_name(f + ".py").read_bytes()
            for f in ["metrics", "rank", "search"]
        )
    ).hexdigest()[:12]
    folder = OUT / "cache" / fingerprint() / version / stage
    folder.mkdir(parents=True, exist_ok=True)
    # Stream checkpoints in full mode instead of keeping millions of grid rows in RAM.
    stream = Parallel(n_jobs=jobs, return_as="generator_unordered", batch_size=1)(
        delayed(grid_one)(key, data, folder / (key + ".json")) for key in ids
    )
    rows = []
    for i, group in enumerate(stream, 1):
        if keep_all:
            rows.extend(group)
        else:
            rows.append(
                min(group, key=lambda d: (-d["auc_cv"], d["cost"], d["C"], d["l1"]))
            )
        if i % 10 == 0 or i == len(ids):
            print(stage, i, "/", len(ids), flush=True)
    return order(pd.DataFrame(rows)).reset_index(drop=True)


def fit_choice(row, train):
    x = train.drop(columns="is_bom")
    with threadpool_limits(1):
        fitted = pipeline(decode(row.id), row.C, row.l1).fit(x, train.is_bom)
    assert fitted["model"].n_iter_[0] < fitted["model"].max_iter
    return fitted


def assess(row, train, valid):
    fitted = fit_choice(row, train)
    p = fitted.predict_proba(valid.drop(columns="is_bom"))[:, 1]
    return dict(
        id=row.id,
        C=row.C,
        l1=row.l1,
        features=fitted["model"].coef_.size,
        nonzero=int((abs(fitted["model"].coef_) > 1e-8).sum()),
        **measure(valid.is_bom.to_numpy(), p, row.threshold),
    )


def named(df):
    return df.assign(method=df.id.map(lambda key: describe(decode(key))))


def save(df, path):
    df.to_csv(path, index=False, encoding="utf-8-sig", float_format="%.15g")


def compare_screen(dev, shards, folder, jobs):
    tables = rankings(dev, shards, jobs)
    for stage, screen in tables.items():
        save(screen, folder / f"screen_{stage}.csv")
    return tables


def export_board(board, folder):
    winners = board.drop_duplicates("id")
    save(named(board), folder / "grid.csv")
    save(named(winners), folder / "leaderboard.csv")
    save(named(pareto(board)), folder / "pareto_frontier.csv")
    for col in ["cost", "sd", "features"]:
        subset = (
            board
            if col == "cost"
            else winners[winners.auc_cv >= winners.auc_cv.max() - 0.002]
        )
        top = subset.sort_values(col, kind="stable").drop_duplicates("id").head(20)
        save(named(top), folder / f"top_{col}.csv")
    return winners


def execute(dev, hold, full, future, mode="six", jobs=8):
    if mode not in ("six", "staged", "full"):
        raise ValueError(mode)
    folder = OUT / mode
    folder.mkdir(parents=True, exist_ok=True)
    shards = run(dev, jobs)
    screens = compare_screen(dev, shards, folder, jobs)

    def select(stage):
        screen = screens[stage]
        if mode == "six":
            chosen = representatives(screen)
            save(named(chosen), folder / f"representatives_{stage}.csv")
            return chosen.id.tolist()
        return shortlist(screen) if mode == "staged" else screen.id.tolist()

    mats = matrices(dev)
    nested = []
    for k, (tr, va) in enumerate(windows(dev)[1:], 1):
        stage = f"inner{k}"
        ids = select(stage)
        board = grid_search(
            ids, grid_data(dev, mats, stage), stage, jobs, mode != "full"
        )
        save(board, folder / f"grid_{stage}.csv")
        for rule, row in [
            ("search", board.iloc[0]),
            ("baseline", board[board.id == BASE_ID].iloc[0]),
        ]:
            nested.append(
                dict(fold=k, rule=rule, **assess(row, dev.iloc[tr], dev.iloc[va]))
            )
    save(named(pd.DataFrame(nested)), folder / "nested.csv")
    ids = select("dev")
    board = grid_search(ids, grid_data(dev, mats, "dev"), "dev", jobs, mode != "full")
    winners = export_board(board, folder)
    # Freeze the choices before any August–September label is used.
    candidates = {
        "auc": winners.iloc[0],
        "baseline": winners[winners.id == BASE_ID].iloc[0],
        "cost": board.sort_values("cost", kind="stable").iloc[0],
        "simple": winners[winners.auc_cv >= winners.auc_cv.max() - 0.002]
        .sort_values("features", kind="stable")
        .iloc[0],
    }
    (folder / "best_configs.json").write_text(
        json.dumps(
            {
                k: dict(row.to_dict(), method=describe(decode(row.id)))
                for k, row in candidates.items()
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    if mode == "six":
        comparison = [assess(row, dev, hold) for _, row in winners.iterrows()]
        save(
            named(pd.DataFrame(comparison)).merge(
                representatives(screens["dev"])[["id", "role"]],
                on="id",
                validate="one_to_one",
            ),
            folder / "representatives_holdout.csv",
        )
    results = []
    for rule, row in candidates.items():
        record = assess(row, dev, hold)
        m = fit_choice(row, full)
        p = m.predict_proba(future)[:, 1]
        assert np.isfinite(p).all() and future.order_id.is_unique
        record.update(
            rule=rule,
            q4_flags=int((p >= row.threshold).sum()),
            q4_at7=int((p >= 0.07).sum()),
        )
        results.append(record)
        if rule == "auc":
            save(
                pd.DataFrame({"order_id": future.order_id, "bom_probability": p}),
                folder / "predictions.csv",
            )
            save(
                pd.DataFrame(
                    {
                        "feature": m["features"].get_feature_names_out(),
                        "beta": m["model"].coef_[0],
                    }
                ),
                folder / "coefficients.csv",
            )
    save(named(pd.DataFrame(results)), folder / "holdout.csv")
    return winners

"""Resumable fold predictions. Use a process per shard, and one BLAS thread per process."""

import hashlib
import os
import time
from pathlib import Path

import numpy as np
import sklearn
from joblib import Parallel, delayed
from threadpoolctl import threadpool_limits

from .data import integrate, partition, read_tables, windows
from .features import FeatureBank, configurations, estimator


def fingerprint():
    h = hashlib.sha256(sklearn.__version__.encode() + np.__version__.encode())
    for p in sorted(Path("data").glob("*.csv")) + [
        Path(__file__).with_name(n + ".py") for n in ("features", "data", "screen")
    ]:
        h.update(p.read_bytes())
    return h.hexdigest()[:14]


def matrices(dev):
    data = []
    for tr, va in windows(dev):
        x = dev.iloc[tr].drop(columns="is_bom")
        f = FeatureBank().fit(x)
        data.append(
            (
                f.transform(x).T.copy(),
                dev.is_bom.values[tr],
                f.transform(dev.iloc[va].drop(columns="is_bom")).T.copy(),
                f,
            )
        )
    return data


def shard(path, cfgs, mats):
    out = np.empty((len(cfgs), len(mats), mats[0][2].shape[1]), dtype=np.float64)
    with threadpool_limits(1):
        m = estimator()
        for j, (x, y, v, f) in enumerate(mats):
            for i, cfg in enumerate(cfgs):
                cols = f.indices(cfg)
                m.fit(x[cols].T, y)
                if m.n_iter_[0] >= m.max_iter:
                    raise RuntimeError(cfg)
                out[i, j] = m.predict_proba(v[cols].T)[:, 1]
    tmp = path.with_suffix(".tmp.npy")
    np.save(tmp, out)
    tmp.replace(path)
    return len(cfgs)


def run(dev, jobs=10, limit=None):
    root = Path("results/cache") / fingerprint()
    root.mkdir(exist_ok=True, parents=True)
    configs = list(configurations())[:limit]
    shards = [
        (root / f"{i:05d}-{len(configs[i : i + 128])}.npy", configs[i : i + 128])
        for i in range(0, len(configs), 128)
    ]
    missing = [(p, c) for p, c in shards if not p.exists()]
    if missing:
        mats = matrices(dev)
        start = time.time()
        done = 0
        for n in Parallel(n_jobs=jobs, return_as="generator_unordered", batch_size=1)(
            delayed(shard)(p, c, mats) for p, c in missing
        ):
            done += n
            if done % 2048 == 0 or done == len(configs):
                print(
                    done,
                    "new configurations in",
                    round(time.time() - start, 1),
                    "seconds",
                    flush=True,
                )
    return shards


if __name__ == "__main__":
    tables = read_tables()
    run(partition(integrate(tables), tables)[0], int(os.getenv("JOBS", "10")))

"""Independent blocks: fit once per training window, select columns per configuration."""

from itertools import product

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BITS = [
    "lines",
    "unit_price",
    "drop_account",
    "drop_bom",
    "count90",
    "recency",
    "contact",
    "longest",
    "drop_shop",
    "lead",
]
ROADS = ["base", "log", "km2", "pc", "pc2"]
PAY = ["raw", "quantile", "log_fd", "bins"]
ROAD_COLS = ["distance_km", "shipping_fee", "expected_delivery_days"]
BASE = (0,) * 14


def configurations():
    return product(range(5), *[range(2)] * 10, range(4), range(2), range(2))


def encode(cfg):
    return "M" + "".join(map(str, cfg))


def decode(key):
    return tuple(map(int, key[1:]))


def describe(cfg):
    return " + ".join(
        [ROADS[cfg[0]]]
        + [k for k, on in zip(BITS, cfg[1:11]) if on]
        + [PAY[cfg[11]]]
        + (["age_q"] if cfg[12] else [])
        + (["discount_q"] if cfg[13] else [])
    )


class Quantizer:
    def __init__(self, mode="quantile", positive=False, k=10):
        self.mode, self.positive, self.k = mode, positive, k

    def fit(self, x):
        x = np.asarray(x, float)
        if self.positive:
            x = x[x > 0]
        if not len(x):
            self.values = np.array([0.0])
            self.edges = np.array([])
            return self
        if self.mode in ("fd", "log_fd"):
            z = np.log1p(x) if self.mode == "log_fd" else x
            self.origin = np.median(z)
            self.width = 2 * np.ptp(np.quantile(z, [0.25, 0.75])) / np.cbrt(len(z))
            self.low, self.high = z.min(), z.max()
        else:
            cuts = np.unique(np.quantile(x, np.linspace(0, 1, self.k + 1)))[1:-1]
            labels = np.searchsorted(cuts, x, side="right")
            occupied = np.unique(labels)
            self.edges = cuts[occupied[1:] - 1]
            self.values = np.array([np.median(x[labels == i]) for i in occupied])
        return self

    def transform(self, x):
        x = np.asarray(x, float)
        if hasattr(self, "width"):
            z = np.log1p(x) if self.mode == "log_fd" else x
            if self.width > 0:
                z = np.clip(
                    self.origin + self.width * np.rint((z - self.origin) / self.width),
                    self.low,
                    self.high,
                )
            q = np.expm1(z) if self.mode == "log_fd" else z
        else:
            q = self.values[np.searchsorted(self.edges, x, side="right")]
        return np.where(x == 0, 0, q) if self.positive else q


def blocks(cfg):
    (
        road,
        lines,
        unit,
        account,
        bom,
        recent,
        recency,
        call,
        streak,
        shop,
        lead,
        pay,
        age,
        disc,
    ) = cfg
    return [
        "common",
        ROADS[road],
        PAY[pay] + str(unit),
        "age" + str(age),
        "disc" + str(disc),
        "call" + str(call),
    ] + [
        b
        for b, on in zip(
            ["lines", "account", "bom", "recent", "recency", "streak", "shop", "lead"],
            [lines, not account, not bom, recent, recency, streak, not shop, lead],
        )
        if on
    ]


class FeatureBank(TransformerMixin, BaseEstimator):
    def __init__(self, cfg=None):
        self.cfg = cfg

    def fit(self, X, y=None):
        self.active_ = None if self.cfg is None else blocks(self.cfg)
        self.quant_ = {}
        self.enc_ = {}
        self.scalers_ = {}
        self._make(X, True)
        return self

    def _make(self, x, fit):
        parts = {}

        def active(k):
            return self.active_ is None or k in self.active_

        def quant(name, mode, positive=False):
            if fit:
                self.quant_[name] = Quantizer(mode, positive).fit(x[name])
            return self.quant_[name].transform(x[name])

        def dummy(col, data):
            if fit:
                self.enc_[col] = OneHotEncoder(
                    drop="first", handle_unknown="ignore", sparse_output=False
                ).fit(data)
            return pd.DataFrame(
                self.enc_[col].transform(data),
                columns=self.enc_[col].get_feature_names_out(),
                index=x.index,
            )

        def add(key, nums=None, flags=None):
            frames = []
            if nums:
                z = pd.DataFrame(nums, index=x.index)
                if fit:
                    self.scalers_[key] = StandardScaler().fit(z)
                frames.append(
                    pd.DataFrame(
                        self.scalers_[key].transform(z),
                        columns=z.columns,
                        index=x.index,
                    )
                )
            if flags is not None:
                frames.append(flags)
            parts[key] = pd.concat(frames, axis=1)

        common = x[["new", "night", "sale", "phone_verified", "other_province"]]
        add(
            "common",
            {
                "log_orders": x.log_orders,
                "old_risk": x.old_risk,
                "new_night": x.new * x.night,
            },
            pd.concat(
                [common, dummy("category", x[["order_channel", "category"]])], axis=1
            ),
        )
        for key, col in [
            ("lines", "n_lines"),
            ("account", "log_reg_days"),
            ("bom", "old_bom"),
            ("recent", "count90"),
            ("recency", "recency"),
            ("streak", "longest"),
            ("lead", "lead_days"),
        ]:
            if active(key):
                add(key, {col: x[col]})
        if active("shop"):
            add("shop", {"rating": x.rating}, x[["is_mall"]])
        if active("call0"):
            add(
                "call0",
                {"missed": x.missed, "new_called": x.new * x.called},
                x[["called", "unconfirmed", "unreachable", "all_missed"]],
            )
        if active("call1"):
            add("call1", flags=dummy("contact", x[["contact"]]))
        for key in ["base", "km2"]:
            if active(key):
                d = {
                    "distance_km": x.distance_km,
                    "distance_sq": (x.distance_km / 1000) ** 2,
                }
                if key == "base":
                    d["expected_delivery_days"] = x.expected_delivery_days
                add(key, d)
        if active("log"):
            add("log", {"log_distance": np.log1p(x.distance_km)})
        if active("pc") or active("pc2"):
            if fit:
                self.pca_ = Pipeline([("scale", StandardScaler()), ("pc", PCA(1))]).fit(
                    x[ROAD_COLS]
                )
            pc = self.pca_.transform(x[ROAD_COLS])[:, 0]
            if active("pc"):
                add("pc", {"pc1": pc})
            if active("pc2"):
                add("pc2", {"pc1": pc, "pc1_sq": pc**2})
        for i in [0, 1]:
            if active("age" + str(i)):
                age = quant("age", "quantile") if i else x.age
                add("age" + str(i), {"age": age, "age_sq": (age - 35) ** 2})
            if active("disc" + str(i)):
                rate = (
                    quant("discount_rate", "quantile", True) if i else x.discount_rate
                )
                add("disc" + str(i), {"discount_rate": rate})
        for mode in PAY:
            if not any(active(mode + str(u)) for u in (0, 1)):
                continue
            if mode == "raw":
                p = x.pay
            else:
                if fit:
                    self.quant_[mode] = Quantizer(mode).fit(x.pay)
                p = self.quant_[mode].transform(x.pay)
            if mode == "bins":
                bins = dummy("pay_bin", pd.DataFrame({"pay_bin": p}, index=x.index))
                interactions = bins.mul(x.new, axis=0).add_prefix("new_")
                enc = pd.concat([bins, interactions], axis=1)
            for u in [0, 1]:
                key = mode + str(u)
                if not active(key):
                    continue
                d = {"log_unit": np.log(p / x.units)} if u else {"units": x.units}
                if mode != "bins":
                    lp = np.log(p / 500000)
                    d.update(log_pay=lp, pay_sq=lp**2, new_pay=lp * x.new)
                add(key, d, enc if mode == "bins" else None)
        keys = self.active_ or list(parts)
        result = pd.concat([parts[k] for k in keys], axis=1)
        if fit:
            self.names_ = result.columns.to_numpy()
            self.indices_ = {}
            j = 0
            for k in keys:
                self.indices_[k] = np.arange(j, j + parts[k].shape[1])
                j += parts[k].shape[1]
        return np.ascontiguousarray(result, dtype=float)

    def transform(self, X):
        return self._make(X, False)

    def indices(self, cfg):
        return np.concatenate([self.indices_[k] for k in blocks(cfg)])

    def get_feature_names_out(self, input_features=None):
        return self.names_


def estimator(C=0.1, r=0.0):
    return LogisticRegression(
        C=C,
        l1_ratio=r,
        solver="saga" if r else "lbfgs",
        random_state=501,
        max_iter=5000,
        tol=0.0002,
    )


def pipeline(cfg, C=0.1, r=0.0):
    return Pipeline([("features", FeatureBank(cfg)), ("model", estimator(C, r))])

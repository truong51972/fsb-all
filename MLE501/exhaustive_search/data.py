from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit


def read_tables(DATA=Path("data")):
    files = [
        "orders_train",
        "orders_test",
        "order_items",
        "customers",
        "sellers",
        "order_history_2024",
        "call_confirmations",
    ]
    tables = {name: pd.read_csv(DATA / f"{name}.csv") for name in files}
    train, test, items, customers, sellers, history, calls = tables.values()
    assert set(train) - set(test) == {"is_bom"} and train.is_bom.isin([0, 1]).all()
    assert train.order_id.is_unique and test.order_id.is_unique
    assert set(train.order_id).isdisjoint(test.order_id)
    assert customers.customer_id.is_unique and sellers.shop_id.is_unique
    assert (
        history.old_order_id.is_unique
        and not calls.duplicated(["order_id", "call_no"]).any()
    )

    assert train.is_bom.notna().all() and all(
        not f.isna().any().any() for f in tables.values()
    )
    assert (
        train.order_id.isin(items.order_id).all()
        and test.order_id.isin(items.order_id).all()
    )
    assert set(train.customer_id).union(test.customer_id) <= set(customers.customer_id)
    assert set(train.shop_id).union(test.shop_id) <= set(sellers.shop_id)
    assert set(history.customer_id) <= set(customers.customer_id)
    return tables


def integrate(tables):
    train, test, items, customers, sellers, history, calls = tables.values()
    orders = pd.concat([train.drop(columns="is_bom"), test], ignore_index=True)
    for col in ["order_time", "handover_time"]:
        orders[col] = pd.to_datetime(orders[col])
    orders = orders.sort_values("order_time").reset_index(drop=True)
    assert (orders.order_time < orders.handover_time).all()
    assert not orders.duplicated(["customer_id", "order_time"]).any()
    assert pd.to_datetime(history.order_date).max() < orders.order_time.min()
    assert (
        items.order_id.isin(orders.order_id).all()
        and calls.order_id.isin(orders.order_id).all()
    )
    orders["prior_2025"] = orders.groupby("customer_id").cumcount()

    def join_orders(frame, source, key):
        result = frame.merge(
            source, on=key, how="left", validate="many_to_one", sort=False
        )
        assert len(result) == len(orders) and result.order_id.equals(orders.order_id)
        return result

    lines = items.assign(amount=items.quantity * items.unit_price)
    basket = lines.groupby("order_id").agg(
        gross=("amount", "sum"),
        n_lines=("product_id", "size"),
        units=("quantity", "sum"),
        item_category=("category", "first"),
        n_categories=("category", "nunique"),
    )
    df = join_orders(orders, basket, "order_id")
    df = join_orders(df, customers, "customer_id")
    df = join_orders(df, sellers, "shop_id")
    assert df.n_categories.eq(1).all() and df.item_category.eq(df.category).all()
    df["pay"] = df.gross - df.discount_amount  # theo đề, không cộng phí giao hàng
    assert df.pay.gt(0).all()
    df["discount_rate"] = df.discount_amount / df.gross
    df["log_pay"] = np.log(df.pay / 500_000)
    old = history.assign(
        cod=history.payment_method.eq("cod"),
        bom=history.outcome.eq("bom_hang"),
    )
    assert old.loc[old.bom, "cod"].all()
    old["eligible"] = old.cod & old.outcome.ne("huy_truoc_giao")
    hist = old.groupby("customer_id").agg(
        old_orders=("old_order_id", "size"),
        old_cod=("cod", "sum"),
        old_eligible=("eligible", "sum"),
        old_bom=("bom", "sum"),
    )
    df = join_orders(df, hist, "customer_id")
    df[hist.columns] = df[hist.columns].fillna(0).astype(int)
    df["old_risk"] = (df.old_bom + 3 * 0.15) / (df.old_eligible + 3)
    df["new"] = (df.old_orders + df.prior_2025 == 0).astype(int)
    df["log_orders"] = np.log1p(df.old_orders + df.prior_2025)
    log = calls.merge(
        orders[["order_id", "order_time", "handover_time"]],
        on="order_id",
        validate="many_to_one",
    )
    start = pd.to_datetime(log.call_time)
    end = start + pd.to_timedelta(log.duration_sec, unit="s")
    log = log.loc[(start >= log.order_time) & (end < log.handover_time)].copy()
    print(f"Cuộc gọi hợp lệ: {len(log):,}/{len(calls):,}")
    log["confirmed"] = log.result.eq("xac_nhan")
    log["unreachable"] = log.result.eq("thue_bao_khong_lien_lac")
    log["missed"] = log.result.eq("khong_nghe_may")
    summary = log.groupby("order_id").agg(
        n_calls=("call_no", "size"),
        confirmed=("confirmed", "max"),
        unreachable=("unreachable", "max"),
        missed=("missed", "sum"),
    )
    df = join_orders(df, summary.astype(int), "order_id")
    df[summary.columns] = df[summary.columns].fillna(0).astype(int)
    df["called"] = df.n_calls.gt(0).astype(int)
    df["unconfirmed"] = df.called - df.confirmed
    df["all_missed"] = ((df.called == 1) & (df.missed == df.n_calls)).astype(int)
    df["call_status"] = np.select(
        [df.called.eq(0), df.confirmed.eq(1)],
        ["Chưa gọi", "Đã xác nhận"],
        default="Chưa xác nhận",
    )
    assert df.order_id.is_unique and len(df) == len(train) + len(test)
    print("Bảng tích hợp:", df.shape)
    df["hour"] = df.order_time.dt.hour
    df["night"] = df.hour.between(0, 5).astype(int)
    df["age"] = df.order_time.dt.year - df.birth_year
    df["other_province"] = df.province.ne(df.delivery_province).astype(int)
    df["reg_days"] = (df.order_time - pd.to_datetime(df.register_date)).dt.days
    assert df.reg_days.ge(0).all()
    df["log_reg_days"] = np.log1p(df.reg_days)
    df["sale"] = df.order_time.dt.day.eq(df.order_time.dt.month).astype(int)

    events = pd.concat(
        [
            pd.to_datetime(history.order_date)
            .rename("date")
            .to_frame()
            .assign(customer_id=history.customer_id),
            orders[["customer_id", "order_time"]].rename(
                columns={"order_time": "date"}
            ),
        ]
    )
    past = (
        events.sort_values("date")
        .groupby("customer_id")
        .date.apply(lambda s: s.to_numpy("datetime64[ns]"))
    )
    counts, recency = np.zeros(len(df)), np.zeros(len(df))
    for customer, pos in df.groupby("customer_id").indices.items():
        dates = past[customer]
        now = df.order_time.iloc[pos].to_numpy("datetime64[ns]")
        stop = dates.searchsorted(now)
        counts[pos] = stop - dates.searchsorted(now - np.timedelta64(90, "D"))
        recency[pos] = np.where(
            stop > 0, (now - dates[stop - 1]) / np.timedelta64(1, "D"), 0
        )
    df["count90"], df["recency"] = counts, np.log1p(recency)
    df["lead_days"] = (df.handover_time - df.order_time).dt.total_seconds() / 86400
    cl = log.sort_values(["order_id", "call_no"])
    cg = cl.groupby("order_id")
    assert cg.size().max() <= 3 and (cg.confirmed.sum() == cg.confirmed.last()).all()
    adj = cl.unreachable & cg.unreachable.shift(fill_value=False)
    streak = (
        cg.unreachable.max().astype(int)
        + adj.groupby(cl.order_id).max().astype(int)
        + (cg.unreachable.sum() == 3).astype(int)
    )
    df["longest"] = df.order_id.map(streak).fillna(0)
    df["contact"] = np.select(
        [
            df.called.eq(0),
            df.unconfirmed.eq(1) & df.unreachable.eq(1),
            df.unconfirmed.eq(1),
            df.unreachable.eq(1),
            df.missed.gt(0),
        ],
        ["no_call", "pending_lost", "pending", "ok_lost", "ok_missed"],
        default="ok",
    )
    assert (counts <= df.old_orders + df.prior_2025).all()
    return df


GAP = pd.Timedelta(days=14)


def partition(df, tables):
    train, test = tables["orders_train"], tables["orders_test"]
    full = df.loc[df.order_id.isin(train.order_id)].copy()
    full["is_bom"] = full.order_id.map(train.set_index("order_id").is_bom)
    future = df.set_index("order_id").loc[test.order_id].reset_index()
    assert full.order_time.max() < future.order_time.min()
    cutoff = pd.Timestamp("2025-08-01")
    dev = full[full.order_time < cutoff - GAP].reset_index(drop=True)
    hold = full[full.order_time >= cutoff].reset_index(drop=True)
    return dev, hold, full, future


def windows(dev):
    # Extra early validation period for choosing the first outer model.
    periods = []
    for tr, va in TimeSeriesSplit(n_splits=5, test_size=1600).split(dev):
        start = dev.order_time.iloc[va[0]]
        tr = tr[(dev.order_time.iloc[tr] < start - GAP).to_numpy()]
        assert len(tr) and dev.handover_time.iloc[tr].max() < start
        periods.append((tr, va))
    return periods

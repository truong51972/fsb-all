import pandas as pd
import pytest
from tracking import build, paired


def test_registry():
    r = build()
    assert set(r.experiment_id) == {f"v{i}" for i in range(1, 8)}
    assert not r.source.str.contains("benchmark_B").any()
    symbol = r.query("method == 'symbol'").set_index("seed")
    assert symbol.fixed.to_dict() == {501: 1, 730: 0, 2026: 0}
    assert symbol.broken.to_dict() == {501: 0, 730: 1, 2026: 1}


def test_invalid_pair():
    y = pd.Series([1, 0])
    for bad in [y[::-1], pd.Series([1, 2]), pd.Series([0, 1], index=[0, 0])]:
        with pytest.raises(ValueError):
            paired(y, y, bad)

import pandas as pd
import pytest
import run


@pytest.mark.parametrize("name", run.TABLES)
def test_input_isolation(tmp_path, name):
    out = run.stage(name, tmp_path)
    assert out == tmp_path / "runs"
    test = tmp_path / "data/test.csv"
    if name == "assessment":
        assert "hong_hoc" in pd.read_csv(test, nrows=0)
    elif name in {"v1b_thresholds", "v2_hybrid", "v7_transfer"}:
        assert "hong_hoc" not in pd.read_csv(test, nrows=0)
    else:
        assert not test.exists()


def test_failed_run_preserves_outputs(tmp_path, monkeypatch):
    from contextlib import nullcontext
    from types import SimpleNamespace
    folder = tmp_path / "runs/hybrid_results"
    folder.mkdir(parents=True)
    sentinel = folder / "oof.csv"
    sentinel.write_text("published")
    (tmp_path / "src").mkdir()
    (tmp_path / "data").mkdir()
    for filename in ["train.csv", "test.csv"]:
        (tmp_path / "data" / filename).write_text("speed,hong_hoc\n1,0\n")
    (tmp_path / "uv.lock").touch()
    monkeypatch.setattr(run, "ROOT", tmp_path)
    noop = lambda *args, **kwargs: None
    monkeypatch.setattr(run, "mlflow", SimpleNamespace(
        start_run=lambda **kwargs: nullcontext(), set_tags=noop, log_params=noop,
        log_artifact=noop, log_artifacts=noop))
    def fail(*args, **kwargs):
        raise RuntimeError("interrupted")
    monkeypatch.setattr(run.pm, "execute_notebook", fail)
    with pytest.raises(RuntimeError, match="interrupted"):
        run.run("v2_hybrid")
    assert sentinel.read_text() == "published"

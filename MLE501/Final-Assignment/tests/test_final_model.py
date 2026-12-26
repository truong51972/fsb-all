import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from final_model import fit_policy, st


def test_policy_reproduces_frozen_benchmark():
    train = pd.read_csv(st.fs.DATA)
    y = train.pop("hong_hoc").to_numpy()
    test = pd.read_csv(st.fs.DATA.with_name("test.csv"), usecols=list(train))
    expected = pd.read_csv(st.fs.ROOT / "runs/benchmark_B/model_A.csv")
    with threadpool_limits(limits=1):
        policy = fit_policy(train, y)
        np.testing.assert_allclose(policy.predict_proba(test)[:, 1], expected.score, atol=1e-12)
        np.testing.assert_array_equal(policy.predict(test), expected.prediction)

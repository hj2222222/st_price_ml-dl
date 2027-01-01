import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import make_features as mf  # noqa: E402


def _sample(n=200):
    rng = np.random.default_rng(0)
    return pd.DataFrame({"Close": 100 + np.cumsum(rng.normal(0, 1, n))})


def test_add_features_columns_and_warmup():
    feats = mf.add_features(_sample())
    for col in ["ma_5", "ma_20", "MACD", "MACD_signal", "BOL_H", "BOL_L", "ret_1", "close_lag1"]:
        assert col in feats
    assert feats["ma_5"].isna().sum() == 4  # 첫 4행만 워밍업
    assert feats["ma_120"].isna().sum() == 119


def test_no_future_leakage():
    """t행의 지표는 t보다 이후 종가에 영향을 받지 않아야 한다."""
    df = _sample()
    base = mf.add_features(df)
    changed = df.copy()
    changed.loc[100:, "Close"] = changed.loc[100:, "Close"] + 50.0
    altered = mf.add_features(changed)
    pd.testing.assert_frame_equal(base.iloc[:100], altered.iloc[:100])

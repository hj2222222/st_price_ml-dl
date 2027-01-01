import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import train_stock as ts  # noqa: E402


def test_time_split_is_chronological():
    df = ts.make_synthetic(n=100)
    X, y = df.drop(columns=["Close"]), df["Close"]
    Xtr, Xte, ytr, yte = ts.time_split(X, y, test_ratio=0.3)
    assert len(Xtr) + len(Xte) == len(X)
    assert Xtr.index.max() < Xte.index.min()
    assert len(ytr) == len(Xtr) and len(yte) == len(Xte)


def test_evaluate_returns_finite_mse():
    df = ts.make_synthetic(n=200)
    X, y = df.drop(columns=["Close"]), df["Close"]
    Xtr, _, ytr, _ = ts.time_split(X, y)
    results = ts.evaluate(Xtr, ytr, n_splits=3)
    assert set(results) == set(ts.MODELS)
    assert all(v > 0 for v in results.values())

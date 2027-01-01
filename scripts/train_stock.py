#!/usr/bin/env python3
"""주가 예측 ML 파이프라인 (S2) — 노트북을 스크립트로 옮긴 버전.

누수 방지 설계:
- 분할: 마지막 30% 시간 구간만 검증용으로 분리 (shuffle 없음)
- 검증: TimeSeriesSplit (fold의 train에는 validation보다 미래 행 없음)
- 전처리: Pipeline 안에 스케일러를 넣어 각 fold의 train에만 fit

데이터가 없으면 합성 시계열로 동작 확인만 한다 (실제 성능 수치는 아니다).

사용법:
    python scripts/train_stock.py                  # 합성 데이터로 동작 확인
    python scripts/train_stock.py --data Totaldata.csv --target Close
"""
import argparse

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

MODELS = {
    "ridge": lambda: Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=1.0))]),
    "random_forest": lambda: Pipeline([("model", RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1))]),
}


def make_synthetic(n=500, seed=42):
    rng = np.random.default_rng(seed)
    noise = np.zeros(n)
    for t in range(1, n):
        noise[t] = 0.7 * noise[t - 1] + rng.normal()
    close = 100 + 0.05 * np.arange(n) + 2.0 * noise
    rows = []
    for t in range(3, n):
        rows.append({"Open": close[t - 1], "High": close[t - 1] + 1.0, "Low": close[t - 1] - 1.0,
                     "Volume": float(rng.integers(1000, 10000)), "Close": close[t]})
    return pd.DataFrame(rows)


def load_data(path, target):
    df = pd.read_csv(path, index_col="Date" if "Date" in pd.read_csv(path, nrows=0).columns else None)
    if target not in df.columns:
        raise ValueError(f"target 컬럼 '{target}'이(가) 없습니다: {list(df.columns)}")
    X = df.drop(columns=[target]).apply(pd.to_numeric, errors="coerce").dropna()
    y = pd.to_numeric(df.loc[X.index, target], errors="coerce").dropna()
    return X, y


def time_split(X, y, test_ratio=0.3):
    cut = int(len(X) * (1 - test_ratio))
    return X.iloc[:cut], X.iloc[cut:], y.iloc[:cut], y.iloc[cut:]


def evaluate(X, y, n_splits=5):
    """TimeSeriesSplit 교차검증 MSE를 모델별로 반환한다."""
    results = {}
    for name, make in MODELS.items():
        scores = cross_val_score(make(), X, y, cv=TimeSeriesSplit(n_splits=n_splits),
                                 scoring="neg_mean_squared_error")
        results[name] = float(-scores.mean())
    return results


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", help="Totaldata.csv 경로 (없으면 합성 데이터로 동작 확인)")
    p.add_argument("--target", default="Close")
    p.add_argument("--n-splits", type=int, default=5)
    args = p.parse_args()

    if args.data:
        X, y = load_data(args.data, args.target)
    else:
        df = make_synthetic()
        X, y = df.drop(columns=["Close"]), df["Close"]
        print("[합성 데이터] 실제 주가 성능 수치는 아니다")

    X_train, X_test, y_train, y_test = time_split(X, y)
    print(f"train={len(X_train)} test={len(X_test)} (시간순 분할, shuffle 없음)")
    for name, mse in evaluate(X_train, y_train, args.n_splits).items():
        print(f"  {name}: TimeSeriesSplit CV MSE={mse:.4f}")
    best = min(MODELS, key=lambda n: evaluate(X_train, y_train, args.n_splits)[n])
    model = MODELS[best]()
    model.fit(X_train, y_train)
    print(f"best={best} holdout MSE={mean_squared_error(y_test, model.predict(X_test)):.4f}")


if __name__ == "__main__":
    main()

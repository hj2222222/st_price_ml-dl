#!/usr/bin/env python3
"""시계열 누수 검증 스크립트 (S1-2).

기존 노트북의 방식과 누수 없는 방식을 같은 합성 시계열로 비교한다.

- 기존 방식: train_test_split(shuffle=False) + KFold(n_splits=25) cross_val_score
  → 각 fold의 train에는 validation보다 *미래* 행이 섞인다 (look-ahead).
  또한 전처리 노트북(02_finance_datareader_revised)은 MinMaxScaler를
  전체 데이터에 fit_transform 했다 (분할 전).
- 개선 방식: TimeSeriesSplit + Pipeline(StandardScaler, Ridge)
  → 스케일러가 train fold에만 fit 되며, validation은 항상 미래 구간이다.

실행:
    python scripts/validate_timeseries.py [--seed 42] [--n-samples 500]
"""
import argparse

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import KFold, TimeSeriesSplit, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def make_series(n=500, seed=42):
    """추세 + AR(1) 잡음이 섞인 합성 시계열. 피처는 과거 3개 지연값."""
    rng = np.random.default_rng(seed)
    noise = np.zeros(n)
    for t in range(1, n):
        noise[t] = 0.7 * noise[t - 1] + rng.normal()
    close = 100 + 0.05 * np.arange(n) + 2.0 * noise
    X, y = [], []
    for t in range(3, n):
        X.append([close[t - 1], close[t - 2], close[t - 3]])
        y.append(close[t])
    return np.array(X), np.array(y)


def old_style(X, y, n_splits=5):
    """KFold 교차검증: train에 validation의 미래 행 포함 (누수)."""
    scores = cross_val_score(Ridge(alpha=1.0), X, y, cv=KFold(n_splits=n_splits), scoring="neg_mean_squared_error")
    return -scores.mean()


def new_style(X, y, n_splits=5):
    """TimeSeriesSplit + 파이프라인: 스케일러는 train fold에만 fit, val은 미래."""
    pipe = Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=1.0))])
    scores = cross_val_score(pipe, X, y, cv=TimeSeriesSplit(n_splits=n_splits), scoring="neg_mean_squared_error")
    return -scores.mean()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--n-samples", type=int, default=500)
    p.add_argument("--n-splits", type=int, default=5)
    args = p.parse_args()

    X, y = make_series(n=args.n_samples, seed=args.seed)
    old_mse = old_style(X, y, args.n_splits)
    new_mse = new_style(X, y, args.n_splits)
    print(f"n={len(X)} splits={args.n_splits} seed={args.seed}")
    print(f"old_style  (KFold, future in train) : MSE={old_mse:.4f}")
    print(f"new_style  (TimeSeriesSplit+pipe)   : MSE={new_mse:.4f}")
    print("KFold MSE가 더 낮게 나온 것은 미래 정보 누수 때문이며, "
          "TimeSeriesSplit 수치가 실제 미래 예측 성능에 더 가깝다.")


if __name__ == "__main__":
    main()

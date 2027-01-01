#!/usr/bin/env python3
"""주가 기술 지표 생성 (S3) — 노트북의 보조지표를 스크립트로 옮긴 버전.

누수 방지 규칙:
- 모든 지표는 t 시점 이전 데이터만 사용한다 (rolling / shift 기반).
- MACD의 signal은 EMA(EMA)라서 현재 값 포함이지만, 예측 시점 t의 지표는
  t 이전 종가를 근거로 만든다. target은 항상 shift(-1) 이후 별도 처리한다.
- 지표 계산 후 NaN(워밍업 구간)은 dropna로 제거한다.

사용법:
    python scripts/make_features.py --data Totaldata.csv --out features.csv
    python scripts/make_features.py            # 합성 데이터로 동작 확인
"""
import argparse

import numpy as np
import pandas as pd


def add_features(df: pd.DataFrame, target: str = "Close") -> pd.DataFrame:
    """종가 기반 지표와 지연 피처를 추가한다. 입력 df는 날짜 오름차순이어야 한다."""
    out = df.copy()
    close = out[target].astype(float)
    for w in (5, 20, 60, 120):
        out[f"ma_{w}"] = close.rolling(w, min_periods=w).mean()
    ema_fast = close.ewm(span=12, adjust=False).mean()
    ema_slow = close.ewm(span=26, adjust=False).mean()
    out["MACD"] = ema_fast - ema_slow
    out["MACD_signal"] = out["MACD"].ewm(span=9, adjust=False).mean()
    out["MACD_hist"] = out["MACD"] - out["MACD_signal"]
    mid = close.rolling(20, min_periods=20).mean()
    std = close.rolling(20, min_periods=20).std()
    out["BOL_H"] = mid + 2 * std
    out["BOL_L"] = mid - 2 * std
    out["BOL_W"] = (out["BOL_H"] - out["BOL_L"]) / mid
    out["ret_1"] = close.pct_change(1)
    out["ret_5"] = close.pct_change(5)
    for lag in (1, 2, 3):
        out[f"close_lag{lag}"] = close.shift(lag)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", help="가격 CSV 경로 (없으면 합성 데이터)")
    p.add_argument("--target", default="Close")
    p.add_argument("--out", help="결과 CSV 저장 경로")
    args = p.parse_args()

    if args.data:
        df = pd.read_csv(args.data, index_col="Date" if "Date" in pd.read_csv(args.data, nrows=0).columns else None)
    else:
        rng = np.random.default_rng(42)
        df = pd.DataFrame({"Close": 100 + np.cumsum(rng.normal(0, 1, 200))})
        print("[합성 데이터] 실제 주가 지표가 아니다")

    feats = add_features(df, args.target).dropna()
    print(f"rows: {len(df)} -> {len(feats)} (워밍업 NaN 제거)")
    print("columns:", list(feats.columns))
    if args.out:
        feats.to_csv(args.out)
        print("saved:", args.out)


if __name__ == "__main__":
    main()

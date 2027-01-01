# 주가 프로젝트 누수 감사 (S1-1)

조사 대상: `주가분석 딥러닝 및 머신러닝/` 노트북 (읽기 전용 스캔, 코드 미변경)

## 확인된 누수 지점

| # | 위치 | 문제 | 심각도 |
|---|---|---|---|
| L1 | `machine learning/machine_learning_modeling.ipynb` 셀 [78][79] | `cross_val_score(..., cv=KFold(n_splits=25))` — 각 fold의 train에 validation보다 **미래** 행 포함 (look-ahead). 시계열에는 `TimeSeriesSplit` 필요. | 높음 |
| L2 | `Data Preprocessing/02_finance_datareader_revised.ipynb` 셀 [34][37] | `MinMaxScaler().fit_transform(new_total[...])` 를 **분할 전에 전체 데이터**에 적용. 스케일러 통계(최소/최대)에 미래 포함. | 높음 |
| L3 | `Deep Learning/0. Data preprocessing example.ipynb` 셀 [11] | `scaler.fit(df[column])` 전체 데이터 fit 후 pickle 저장. 분할 시점에 따라 누수. | 중간 |
| L4 | `machine learning/machine_learning_modeling.ipynb` 셀 [9] | `train_test_split(..., shuffle=False)` 자체는 시간순이라 OK이나, 이후 KFold(L1)가 이 분할을 무력화. | — (L1로 귀결) |
| L5 | `Data Preprocessing/+Ref_02_ml_process_in_detail (1).ipynb` 셀 [259] 부근 | `train_test[:3500]` / `fit_transform` 전체 피팅 패턴 — 해당 노트북은 고객 데이터(주가 아님)라 주가 파이프라인과 무관하나, 동일 패턴 주의. | 참고 |

## 미확인 (데이터 미포함)

- 원본 `Totaldata.csv` / `X_train.csv`는 레포에 없어 실제 지표 재현 불가. 합성 시계열로 방법론만 검증 (`scripts/validate_timeseries.py`).
- DL 노트북(1~5번)의 윈도우/시퀀스 분할 위치는 데이터 파일이 없어 확인 못 함.

## 대응 (S1-2)

- `scripts/validate_timeseries.py`: KFold vs TimeSeriesSplit 비교 (스케일러는 Pipeline 안에 넣어 train fold에만 fit).

# 주가분석

![Python](https://img.shields.io/badge/Python-3.12-blue)
![scikit--learn](https://img.shields.io/badge/scikit--learn-TimeSeriesSplit-orange)
![Status](https://img.shields.io/badge/pipeline-leakage--free-green)

<p align="center">
  <img src="./images.jpg" width="800px" height="400px">
</p>

`FinanceDataReader`로 주가 데이터를 받아와 **머신러닝**과 **딥러닝** 두 가지 방법으로 주가 분석을 진행한 프로젝트입니다.

관련 논문: 금융 특화 감정 분석 기반 딥러닝 시계열 코스피 예측 (KCI 등재, ART003107079)

## 목차

- [구조](#구조)
- [실행](#실행)
- [누수 없는 검증 파이프라인 (S1~S3, 2027-01-01)](#누수-없는-검증-파이프라인-s1s3-2027-01-01)
- [알려진 한계](#알려진-한계)

## 구조

```text
주가분석 딥러닝 및 머신러닝/
├── Data Preprocessing/        # 데이터 수집·전처리 (listed_companies.csv 등)
├── Deep Learning/             # LSTM 등 딥러닝 모델 학습·예측 (models/에 체크포인트)
├── machine learning/          # 머신러닝 모델링, train.csv
├── 머신러닝 결과물(모델링)/     # 최종 머신러닝 결과 (Totaldata, 종목별 RMSE 이미지)
└── 딥러닝 결과물/              # 최종 딥러닝 결과 (AcademyProject 체크포인트)

scripts/                        # S1~S3 누수 없는 검증 파이프라인
tests/                          # 파이프라인 회귀 테스트
reports/leakage-audit.md        # 기존 노트북 누수 지점 감사
```

## 실행

```bash
pip install -r requirements.txt
jupyter notebook
```

- 노트북 순서: 데이터 전처리 → 데이터셋 병합 → 모델 학습 → 예측. 폴더 내 노트북을 순서대로 실행하세요.
- `ta-lib`는 시스템 라이브러리 설치가 필요할 수 있습니다 (예: `sudo apt install ta-lib`).

## 알려진 한계

- `.hdf5` 체크포인트 4개(총 약 100MB)가 Git 히스토리에 그대로 포함되어 있어 클론이 무겁습니다. LFS나 GitHub Release로 이전하는 것이 다음 과제입니다.
- 폴더명과 일부 파일명이 한글입니다. Windows/macOS 간 유니코드 정규화(NFC/NFD) 차이로 경로가 깨질 수 있습니다.
- `example/` 하위의 중복 노트북 2개(원본과 바이트 단위 동일)는 정리했습니다.
- 데이터는 수집 시점 스냅샷이며, 현재 시점의 주가로 재학습되지 않았습니다.

## 누수 없는 검증 파이프라인 (S1~S3, 2027-01-01)

기존 노트북은 `KFold` 검증과 분할 전 `MinMaxScaler` 전체 fit 으로 미래 정보가 섞이는 문제가 있었습니다 (`reports/leakage-audit.md`).
이를 고친 스크립트 버전이 `scripts/`에 있습니다.

```bash
pip install pandas numpy scikit-learn pytest
python scripts/make_features.py --data Totaldata.csv --out features.csv
python scripts/train_stock.py --data Totaldata.csv --target Close
python -m pytest tests/ -q
```

| 스크립트 | 하는 일 |
|---|---|
| `scripts/validate_timeseries.py` | KFold vs TimeSeriesSplit 비교 (합성 시계열) |
| `scripts/make_features.py` | MA/MACD/볼린저/수익률/지연 피처 (현재 시점 이전 데이터만 사용) |
| `scripts/train_stock.py` | 시간순 분할 + `TimeSeriesSplit` + Pipeline 내 스케일링 |
| `reports/leakage-audit.md` | 기존 노트북 누수 지점 감사 (L1~L5) |

`--data`가 없으면 합성 데이터로 동작만 확인합니다. 원본 `Totaldata.csv`는 레포에 없어 실제 성능 지표는 재현하지 못했습니다.

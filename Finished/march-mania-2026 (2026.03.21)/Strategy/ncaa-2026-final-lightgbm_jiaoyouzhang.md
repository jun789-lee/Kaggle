# NCAA 2026 | Final - LightGBM — jiaoyouzhang

- **원본**: https://www.kaggle.com/code/jiaoyouzhang/ncaa-2026-final-lightgbm
- **추천수**: 191 | **작성일**: 2026-03-16
- **기반**: Theo Viel의 클래식 baseline 구조
- **핵심 가치**: 깔끔하고 재현성 높은 LightGBM baseline. GapAvg 피처 정의 출처.

---

## 핵심 아이디어 요약

단순하지만 효과적인 피처 3개 차이값으로 LightGBM 분류:
- `SeedDiff` = 시드 차이
- `WinRatioDiff` = 승률 차이
- `GapAvgDiff` = 평균 점수차 강도 차이

**대칭 학습**: 승팀/패팀 행을 각각 A/B로 뒤집어서 2배로 학습 데이터 확보
**CV 전략**: 2017~2025 각 시즌을 하나씩 validation으로 사용

---

## 피처 정의 (코드 기준)

### GapAvg — 핵심 피처
```python
# 승리 경기 평균 점수차
gap_win = df.groupby(['Season', 'WTeamID'])['ScoreGap'].mean()
# 패배 경기 평균 점수차 (절대값)
gap_loss = df.groupby(['Season', 'LTeamID'])['ScoreGap'].mean()

# 종합 점수차 강도: 이긴 경기에서 얼마나 압도했고, 진 경기에서 얼마나 졌는가
GapAvg = (NumWins * GapWins - NumLosses * GapLosses) / (NumWins + NumLosses)
```

`GapAvg`의 의미:
- 높을수록 → 이길 때 많이 이기고, 질 때 조금 짐 (강팀)
- 낮을수록 → 이길 때 조금 이기고, 질 때 많이 짐 (약팀)
- 단순 승률보다 압도 강도를 반영

### WinRatio
```python
WinRatio = NumWins / (NumWins + NumLosses)
```

---

## 학습 구조

### 대칭 데이터 구성 (중요)
```python
def add_loosing_matches(df):
    # 승팀 관점: W→A, L→B, 타겟=1
    # 패팀 관점: W→B, L→A, 타겟=0 (뒤집기)
    win_df = df.rename(columns={승팀→A, 패팀→B})
    lose_df = df.rename(columns={승팀→B, 패팀→A})
    return pd.concat([win_df, lose_df])
```

→ 실제 경기 1개 → 학습 행 2개 (A이김 + B이김 관점 모두 학습)
→ 모델이 어느 팀이 T1이든 대칭적으로 예측하게 됨

### 차이값 피처
```python
cols_to_diff = ['Seed', 'WinRatio', 'GapAvg']
for col in cols_to_diff:
    df[col + 'Diff'] = df[col + 'A'] - df[col + 'B']
```

**최종 피처 목록**:
```python
features = [
    "SeedA", "SeedB",
    "WinRatioA", "WinRatioB",
    "GapAvgA", "GapAvgB",
    "SeedDiff", "WinRatioDiff", "GapAvgDiff"
]
```

---

## LightGBM 파라미터

```python
lgb_params_clf = {
    'objective': 'binary',
    'metric': 'binary_logloss',
    'boosting_type': 'gbdt',
    'num_leaves': 31,
    'learning_rate': 0.05,
    'feature_fraction': 0.8,
    'bagging_fraction': 0.8,
    'bagging_freq': 5,
    'verbose': -1,
    'n_estimators': 1000,
    'early_stopping_rounds': 50
}
```

---

## CV 전략

```python
for season in seasons[1:]:          # 2018, 2019, ..., 2025 순서로 반복
    df_train = df[df['Season'] < season]   # 해당 시즌 이전 전부
    df_val   = df[df['Season'] == season]  # 해당 시즌 1개
```

**주의**: 2017부터 학습 시작 (더 오래된 시즌 제외). 우리는 2003부터 시작.

### 예측값 후처리
```python
# MinMax 정규화 (각 fold별 독립적으로)
pred = (pred - pred.min()) / (pred.max() - pred.min())
pred = np.clip(pred, 0, 1)
```

**최종 예측**: 모든 fold의 test 예측 평균

---

## 우리 pipeline 대비 인사이트

| 항목 | jiaoyouzhang | 우리 pipeline |
|------|--------------|---------------|
| 학습 시작 연도 | 2017 | 2003 |
| 피처 수 | 9개 (단순) | 30개 |
| GapAvg 피처 | 있음 | 없음 (추가 예정) |
| 대칭 학습 | 있음 | 있음 |
| 예측 후처리 | MinMax 정규화 | clip(0.05, 0.95) |
| ELO | 없음 | 있음 |
| Massey | 없음 | 있음 |
| 남녀 분리 | 없음 (통합) | 없음 (통합) |

### 우리가 참고할 것

1. **GapAvg 피처 정의**: 우선순위 7 (Four Factors 묶음)에 이미 포함됨. 이 노트북이 출처.
2. **MinMax 정규화 후처리**: 우리 clip 방식 대신 시도해볼 수 있음
3. **단순 baseline 점수 참고**: 이 노트북의 CV는 우리 baseline과 비교 기준이 됨

---

## CV 점수 참고

노트북 내 출력: `Local CV is 0.xxx` (정확한 값은 실행 결과에 따름)
imaadmahmood 노트북에서 "Qasimi (LGB+XGB+CAT): 0.110" 언급 — 유사 구조 기준.

---

## 적용 우선순위

- GapAvg: **우선순위 7 (Four Factors 묶음)** — 이미 Strategy에 등록됨
- 대칭 학습 방식: 우리 pipeline에 이미 적용 여부 확인 필요
- MinMax 후처리: Isotonic Calibration(우선순위 6)과 비교 실험 가능

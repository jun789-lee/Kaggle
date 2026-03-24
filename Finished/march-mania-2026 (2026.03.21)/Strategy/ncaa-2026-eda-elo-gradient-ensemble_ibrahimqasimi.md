# NCAA 2026 EDA, ELO Ratings & Gradient Ensemble — ibrahimqasimi

- **원본**: https://www.kaggle.com/code/ibrahimqasimi/ncaa-2026-eda-elo-ratings-and-gradient-esemble
- **핵심 가치**: 가장 종합적인 공개 파이프라인. ELO + Four Factors + SOS + Momentum + Conference + Coach + LGB+XGB+CAT 앙상블.
- **참고 성능**: imaadmahmood 노트북에서 "Qasimi(LGB+XGB+CAT): 0.110" 언급

---

## 전체 파이프라인 구조

```
정규시즌 Compact + Detailed 결과
    ↓
[1] ELO 레이팅 (margin-adjusted, 홈코트 보정, 시즌 간 평균회귀)
[2] Four Factors 효율성 지표 (20개 피처)
[3] SOS (상대팀 평균 ELO)
[4] Momentum (최근 10경기 승률)
[5] Conference Strength (컨퍼런스 평균 ELO)
[6] Coach Experience (코치 커리어 토너먼트 경험, 남성부만)
    ↓
피처 차이값 계산 (team1 - team2)
    ↓
LightGBM + XGBoost + CatBoost 단순 평균 앙상블
    ↓
clip [0.02, 0.98]
```

---

## ELO 구현 (우리와의 차이 중심)

```python
def build_elo(rs_df, trn_df, sec_df, K=20, HOME=100, REV=0.75):
    # 정규시즌 + 토너먼트 + secondary 토너먼트 모두 포함해서 ELO 업데이트
    # 순서: Season, DayNum 오름차순 정렬

    # 시즌 간 평균회귀: 75% 회귀 (공격적)
    for tid in elo:
        elo[tid] = 1500 * (1 - REV) + elo[tid] * REV  # REV=0.75

    # 홈코트 보정: 기대값 계산에만 적용 (레이팅에 저장 안 함)
    ha = HOME if wl == "H" else (-HOME if wl == "A" else 0)
    we = 1.0 / (1.0 + 10.0 ** ((elo[li] - elo[wi] - ha) / 400.0))

    # 승부차 로그 보정 (cap 없음)
    k = K * np.log(max(abs(ws - ls), 1) + 1)
    elo[wi] += k * (1 - we)
    elo[li] -= k * (1 - we)
```

| 파라미터 | ibrahimqasimi | imaadmahmood | 우리 pipeline |
|----------|---------------|--------------|---------------|
| 초기값 | 1500 | 1500 | ? |
| K (regular) | 20 | 20 | ? |
| HOME bonus | **100** | 75 | 없음 |
| 평균회귀 | **75%** | 30% | 없음 |
| 승부차 cap | 없음 | 25점 | 없음 |
| Secondary tourney | **포함** | 미포함 | 미포함 |
| width (분모) | 400 | 400 | ? |

**핵심 차이**:
- 평균회귀 75% — imaadmahmood의 30%보다 훨씬 공격적
- HOME=100 — imaadmahmood의 75보다 큰 홈코트 보정
- Secondary 토너먼트(NIT 등) 결과도 ELO 업데이트에 포함

---

## Four Factors 피처 (20개)

```python
# 공격 지표
efg    = (FGM + 0.5 * F3M) / FGA           # 유효 FG율
tor    = TO / poss                          # 턴오버율
orpct  = OR / (OR + 상대DR)                 # 공격 리바운드율
ftr    = FTM / FGA                          # 자유투율
f3pct  = F3M / F3A                          # 3점슛 성공률
astr   = Ast / FGM                          # 어시스트율

# 수비 지표 (상대팀 기준)
oefg   = (oFGM + 0.5 * oF3M) / oFGA        # 허용 유효 FG율
otor   = oTO / oposs                        # 유도 턴오버율
oorpct = oOR / (oOR + DR)                   # 허용 공격 리바운드율
oftr   = oFTM / oFGA                        # 허용 자유투율
of3pct = oF3M / oF3A                        # 허용 3점슛 성공률

# 효율성
poss   = FGA - OR + TO + 0.475 * FTA        # 포제션 추정
oeff   = pts / poss * 100                   # 공격 효율 (per 100 poss)
deff   = ops / oposs * 100                  # 수비 효율 (per 100 poss)
neff   = oeff - deff                        # 순 효율 (공격 - 수비)

# 기타
pace   = (poss + oposs) / (2 * n)           # 경기 페이스
stlpg  = Stl / n                            # 경기당 스틸
blkpg  = Blk / n                            # 경기당 블락
drbpg  = DR / n                             # 경기당 수비 리바운드
```

**우리 pipeline에 없는 것**: oefg, otor, oorpct, oftr (수비 Four Factors), f3pct, of3pct, astr, stlpg, blkpg, drbpg, pace, neff

---

## SOS (Strength of Schedule)

```python
def compute_sos(cdf, elo_d):
    # 정규시즌 각 경기에서 상대팀 ELO를 가져와 평균
    a["oe"] = a.apply(lambda r: elo_d.get((r["Season"], r["O"]), 1500), axis=1)
    return a.groupby(["Season", "T"])["oe"].mean()
```

→ "상대팀 평균 ELO" 방식. 우리 Strategy 우선순위 4와 동일한 접근.

---

## Momentum (최근 10경기)

```python
def momentum(cdf, N=10):
    # 정규시즌 마지막 10경기 승률
    return (pd.concat([win_df, loss_df])
              .sort_values(["Season", "T", "DayNum"])
              .groupby(["Season", "T"]).tail(N)
              .groupby(["Season", "T"])["W"].mean())
```

→ 우리 Strategy 우선순위 4의 Rolling Form과 동일. 단 점수차 평균은 미포함.

---

## Conference Strength

```python
def conf_str(conf_df, elo_d):
    # 컨퍼런스 소속 모든 팀의 ELO 평균
    rows.append({"Season": s, "CA": c, "ce": np.mean(el)})
```

→ 파워컨퍼런스(ACC, Big Ten 등) 팀이 자동으로 높은 conf 피처를 가짐.
→ 우리 pipeline에 없는 피처. 추가 시 약 1~2% 효과 기대.

---

## Coach Experience (남성부만)

```python
# 코치의 커리어 NCAA 토너먼트 출전 횟수 (누적)
ct["cexp"] = ct.groupby("CoachName").cumcount()

# 현재 팀에서의 재임 기간 (시즌 수)
ce2["tenure"] = ce2.groupby(["TeamID", "grp"]).cumcount() + 1
```

→ 노련한 코치 = 토너먼트에서 강함이라는 가설. 남성부 데이터에만 MTeamCoaches.csv 존재.

---

## 모델 구조 (LGB + XGB + CAT 단순 평균)

### 공통 파라미터 철학
```python
# 세 모델 공통 설정
n_estimators = 2000       # early stopping으로 조기 종료
learning_rate = 0.02      # 느리게 학습 (과적합 방지)
min_child_samples = 15    # 리프 최소 샘플 (과적합 방지)
subsample = 0.8
colsample_bytree = 0.8
early_stopping_rounds = 200
```

### LightGBM
```python
lgb.LGBMClassifier(num_leaves=31, reg_alpha=0.1, reg_lambda=1.0)
```

### XGBoost
```python
xgb.XGBClassifier(max_depth=5, min_child_weight=15, reg_alpha=0.1, reg_lambda=1.0)
```

### CatBoost
```python
CatBoostClassifier(depth=5, min_data_in_leaf=15, l2_leaf_reg=3.0)
```

### 앙상블
```python
ens_pred = np.clip((lgb_pred + xgb_pred + cat_pred) / 3.0, 0.02, 0.98)
```

---

## CV 전략

```
Train: 2003~2021 (남성부), 2010~2021 (여성부)
Val:   2022, 2023, 2024, 2025 (고정 holdout)
```

**우리 CV와의 차이**: 우리는 leave-one-year-out (val이 매번 바뀜), 이 노트북은 4년 고정 holdout.

---

## EDA 핵심 발견

- **시드 차이가 가장 강력한 단일 예측 변수** — 시드 차이 10 이상이면 상위 시드 승률 90%+
- **여성부가 남성부보다 이변이 적음** (chalk 경향)
- **홈코트 어드밴티지**: 역대 58~60% 수준으로 일정
- **SEC, Big Ten, Big 12가 토너먼트 독점** — 2025년 SEC만 14팀

---

## 우리 pipeline에서 참고할 것

| 피처/기법 | 우리 Strategy 우선순위 | 비고 |
|-----------|----------------------|------|
| SOS (평균 ELO) | 우선순위 4 | 이 노트북과 동일한 방식 |
| Momentum (10경기) | 우선순위 4 | 점수차 평균도 추가하면 더 좋음 |
| 수비 Four Factors (oefg, otor 등) | 우선순위 9 (Opponent Stats) | 이 노트북에서 가장 풍부하게 구현 |
| Conference Strength | 미등록 | 추가 고려 가능 |
| ELO 홈코트 HOME=100 | 우선순위 3 | imaadmahmood는 75, 이 노트북은 100 |
| ELO 평균회귀 75% | 우선순위 3 | imaadmahmood는 30%, 더 공격적 |
| Secondary Tourney ELO 포함 | 우선순위 3 | 우리는 미포함 |
| LGB + XGB + CAT | 현재 lgbm 단독 | 앙상블 시 참고 |
| clip [0.02, 0.98] | 우리는 [0.025, 0.975] | 유사 |

---

## 주의사항

- **Isotonic Calibration 없음**: 진단 섹션 있지만 실제 적용 안 함. 우리가 추가하면 추가 개선 여지.
- **평균회귀 75%**: 매우 공격적. 이 값이 0.110 달성에 기여했을 수 있으나, 우리 CV에서 별도 검증 필요.
- **Secondary 토너먼트 포함**: NIT 등 포함 시 데이터 증가하지만 토너먼트와 강도 차이 있음.

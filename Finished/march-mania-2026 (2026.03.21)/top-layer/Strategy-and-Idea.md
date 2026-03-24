# Strategy and Idea

> **CV 기준선**: Mean 0.17537 (Val2022: 0.18726 / Val2023: 0.21481 / Val2024: 0.16554 / Val2025: 0.13387)
> **목표**: 동메달권 진입 (2025 기준 ~0.11257 이하)
> **적용 원칙**: 하나씩 적용 → CV 비교 → 개선 시 채택, 악화 시 폐기

---

## 실행 구조 — 두 트랙 병렬 운용

```
Track 1: goto_conversion  [완료 — submission CSV 확보]
  베팅 배당률 → goto_conversion 알고리즘 → 매치업 확률
  → 2025년 Silver 검증 (0.10921). 단독 제출 시 메달 안전망 확보.
  → ELO/피처 개선이 개입할 여지 없음. 독립적 예측.
  → 파일: data/ensemble purpose/goto_conversion_submission.csv

Track 2: Our Pipeline  [진행 중]
  게임 데이터 → 피처 개선(ELO·SOS·Four Factors...) → LightGBM → 매치업 확률
  → 현재 CV 0.17537. 목표: 0.13 이하로 개선.
  → Isotonic Calibration은 이 트랙에만 적용.

Track 3: Ensemble  [조건부]
  α × goto_conversion + (1-α) × pipeline
  → pipeline CV가 ~0.13 이하로 내려올 때만 시도할 것.
  → 현재 CV 0.17537 상태에서 앙상블하면 goto_conversion 오염 위험.
```

**최종 제출 후보** (마감 전 판단):
- goto_conversion 단독 (기본 선택 — Silver 검증됨)
- 앙상블 (pipeline 충분히 개선됐을 때만)

**Isotonic Calibration**: pipeline 전용. goto_conversion에는 불필요 (시장이 이미 보정).

---

---

## 그룹 A — 구조/패러다임 변경 (가장 큰 효과 기대)

---

## 우선순위 1 — goto_conversion [MUST]
> 역대 매년 메달권 검증. 외부 데이터 필요하므로 가장 먼저 착수.

### [PENDING] goto_conversion — 베팅 배당률 기반 확률 변환

- **Source**: `/Users/junlee789/Kaggle/march-mania-2026 (03.21)/Reference/2026/Code/goto_conversion🥇🥈🥈🥉🥉winning solution.md`
- **Priority**: 최우선 구현 — 어떤 수를 써서라도 반드시 구현
- **Description**: 베팅 배당률을 토너먼트 진출 확률로 변환한 뒤, goto_conversion 알고리즘으로 매치업별 확률을 계산. 단순 multiplicative 변환 대신 favourite-longshot bias를 보정해 강팀의 실력을 더 정확히 반영
- **구현 방향**:
  1. 외부 베팅 배당률 데이터 수집 (ESPN, OddsShark, 또는 Kaggle 공개 데이터셋)
  2. `pip install goto-conversion` 으로 라이브러리 설치
  3. 각 팀의 토너먼트 라운드별 진출 확률 → goto_conversion으로 매치업 확률 변환
  4. 기존 pipeline 예측값과 앙상블 (가중 평균)
- **Expected effect**: 정규시즌 garbage time으로 과소평가된 강팀 보정 → 전반적 예측 정확도 향상. 역대 매년 메달권 성적 달성 (2022 Gold, 2025 Silver 직접 제출)
- **CV before**: Mean 0.17537
- **CV after**: —
- **Decision**: —

---

## 우선순위 2 — PointDiff 회귀 → Spline 확률 변환
> 2025년 1위 핵심 기법. asimandia 노트북에서도 동일 구조 확인. 구조 변경이라 피처 실험 전 단독 테스트 필수.

### [PENDING] PointDiff 회귀 → Spline 확률 변환 (2025 1위 핵심 기법)

- **Source**: `/Users/junlee789/Kaggle/march-mania-2026 (03.21)/Reference/2026/Code/2025 1st Place Solution (modeh7) — 2026 Adaptation.md`
- **Description**: 승/패 분류 대신 점수차(PointDiff)를 회귀로 예측한 뒤, OOF 예측값으로 UnivariateSpline을 학습해 확률로 변환.
  ```python
  spline_model = UnivariateSpline(np.clip(pred, -t, t), label, k=5)
  prob = np.clip(spline_model(np.clip(pred, -t, t)), 0.01, 0.99)
  ```
- **Expected effect**: 분류보다 점수차 회귀가 더 많은 정보를 학습 → Brier Score 직접 개선. 2025년 1위 + asimandia 노트북 동시 검증 기법
- **CV before**: Mean 0.17537
- **CV after**: —
- **Decision**: —

---

## 우선순위 3 — CV 방식 전환 (leave-one-season-out)
> 현재 4개 연도 고정 validation보다 전 시즌 leave-one-out이 더 안정적인 CV 추정. asimandia 노트북에서 확인.

### [PENDING] CV 방식 전환 — 전 시즌 leave-one-season-out

- **Source**: asimandia/not-this-year-s-raddar-notebook (Kaggle)
- **Description**: 현재 파이프라인은 Val 2022/2023/2024/2025 4개 연도만 validation에 사용. 노트북 방식은 모든 시즌에 대해 하나씩 제외하는 leave-one-season-out CV를 적용 — 모델 수도 시즌 수만큼 생성되고, 예측 시 전 모델 평균을 냄.
  ```python
  for oof_season in set(tourney_data.Season):
      x_train = tourney_data.loc[tourney_data["Season"] != oof_season, features]
      x_val   = tourney_data.loc[tourney_data["Season"] == oof_season, features]
      # 학습 후 OOF 수집
  ```
- **주의**: CV 방식 변경은 모든 후속 실험의 기준선을 바꿈. 우선순위 2(PointDiff+Spline)와 함께 또는 직후에 적용.
- **Expected effect**: CV 추정 안정성 향상 + 예측 시 앙상블 효과(전 모델 평균) → Brier Score 소폭 개선
- **CV before**: Mean 0.17537
- **CV after**: —
- **Decision**: —

---

## 그룹 B — 핵심 피처 품질 개선 (중간 효과)

---

## 우선순위 4 — ELO 개선 묶음
> ELO는 최중요 피처. 개선 시 SOS(상대팀 평균 ELO)에도 downstream 효과. SOS보다 선행 필수.

### [PENDING] ELO 홈코트 보정 + 승부차 로그 보정 + 시즌 간 평균회귀

- **Source**: `/Users/junlee789/Kaggle/march-mania-2026 (03.21)/Reference/2026/Code/Elo + Massey Ordinals + Four Factors Ensemble.md`
- **Description**:
  1. **홈코트 보정**: 홈팀 기대값 계산 시 ELO +75 보너스 적용 (레이팅 자체엔 저장 안 함)
  2. **승부차 로그 보정**: K-factor를 `ln(margin+1)/ln(cap+1)` 로 스케일링 — 대승일수록 ELO 변화 더 큼
  3. **시즌 간 평균회귀**: 매 시즌 시작 시 ELO를 초기값 방향으로 30% 회귀 — 이월 효과 완화
- **Expected effect**: ELO 예측력 향상 → elo 피처 품질 개선. SOS 피처도 함께 개선됨
- **CV before**: Mean 0.17537
- **CV after**: —
- **Decision**: —

---

## 우선순위 5 — SOS + Rolling Form 묶음
> ELO 개선 후 적용해야 SOS 효과 극대화. 함께 테스트.

### [PENDING] SOS (Strength of Schedule) + Rolling Form (최근 10경기)

- **Source**:
  - `/Users/junlee789/Kaggle/march-mania-2026 (03.21)/Reference/2026/Code/🏀 March ML Mania 2026 | HistGB + XGB + CatBoost.md`
  - `/Users/junlee789/Kaggle/march-mania-2026 (03.21)/Reference/2026/Code/Elo + Massey Ordinals + Four Factors Ensemble.md`
- **Description**:
  1. **SOS**: 정규시즌 상대팀 평균 ELO를 SOS 피처로 추가. "얼마나 강한 상대를 이겼는가"를 반영
  2. **Rolling Form**: 정규시즌 마지막 10경기 승률 + 평균 점수차 추가. 시즌 말 momentum 포착
- **Expected effect**: 약한 상대만 이긴 팀 식별 + 후반 상승세/하락세 팀 구분 → CV 개선 기대
- **CV before**: Mean 0.17537
- **CV after**: —
- **Decision**: —

---

## 우선순위 6 — 여성부 NET Rankings
> Massey=0인 여성부 매치업에 실질적인 랭킹 신호 추가. 보류에서 승격.

### [PENDING] 여성부 NET Rankings 피처 추가

- **Source**: `/Users/junlee789/Kaggle/march-mania-2026 (03.21)/Reference/2026/discussion/NET rankings for Women's teams.md`
- **Description**: 외부 데이터셋 `sqlrockstar/wncaa-net`에서 여성부 NET Rankings를 가져와 여성부 피처로 추가. 현재 Massey는 남성부만 존재해 여성부 매치업에 0으로 채워짐
- **Expected effect**: 여성부 예측에 랭킹 기반 신호 추가 → 여성부 CV 개선 기대. Massey 공백이 크므로 효과 가능성 높음
- **CV before**: Mean 0.17537
- **CV after**: —
- **Decision**: —

---

## 우선순위 7 — 여성부 GLM (M+W 통합)
> 현재 GLM은 남성부만 계산. 여성부 매치업에 GLM quality = 결측. asimandia 노트북에서 누락 확인.

### [PENDING] 여성부 GLM 피처 추가 (M+W 통합 GLM)

- **Source**: asimandia/not-this-year-s-raddar-notebook (Kaggle)
- **Description**: 현재 파이프라인의 GLM quality는 남성부(compact + seeds)만 대상. 노트북은 남성(2003+)과 여성(2010+)을 각각 GLM 피팅해 M+W 통합 quality 피처를 제공.
  ```python
  # 노트북 구현 방식
  for s in seasons:
      if s >= 2010:  # 여성부
          glm_quality.append(team_quality(s, men_women=0))
      if s >= 2003:  # 남성부
          glm_quality.append(team_quality(s, men_women=1))
  ```
  - 토너먼트 팀 + "강팀을 이긴 팀"만 GLM에 포함 (비토너먼트팀은 TeamID="0000"으로 마스킹)
  - 여성부 GLM quality가 없으면 해당 피처가 결측 또는 0으로 채워져 여성부 예측 품질 저하
- **Expected effect**: 여성부 매치업에 GLM quality 신호 추가 → 여성부 CV 직접 개선
- **CV before**: Mean 0.17537
- **CV after**: —
- **Decision**: —

---

## 그룹 C — 확률 보정 (모델 확정 후 최종 polish)

---

## 우선순위 8 — Isotonic Calibration
> 모델 구조·피처 확정 후 마지막에 적용. 단독 테스트.

### [PENDING] Isotonic Calibration (확률 보정)

- **Source**: `/Users/junlee789/Kaggle/march-mania-2026 (03.21)/Reference/2026/Code/🏀 March ML Mania 2026 | HistGB + XGB + CatBoost.md`
- **Description**: 모델 출력 확률을 Isotonic Regression으로 보정. OOF 예측값에만 fit해서 과적합 방지. 최종 예측값을 `[0.025, 0.975]`로 클리핑
- **Expected effect**: 과신뢰/과소신뢰 확률 교정 → Brier Score 직접 개선
- **CV before**: Mean 0.17537
- **CV after**: —
- **Decision**: —

---

## 그룹 D — 보조 피처 (점진적 소폭 개선)

---

## 우선순위 9 — Four Factors 품질 지표 묶음
> 보조 피처들. 구조 변경 이후에 추가. 함께 테스트.

### [PENDING] MarginStd + FTRateStd + AstTORat + GapAvg

- **Source**:
  - `/Users/junlee789/Kaggle/march-mania-2026 (03.21)/Reference/2026/Code/Elo + Massey Ordinals + Four Factors Ensemble.md`
  - `/Users/junlee789/Kaggle/march-mania-2026 (03.21)/Reference/2026/Code/NCAA 2026 | Final - LightGBM.md`
- **Description**:
  1. **MarginStd**: 점수차 표준편차 — 팀 경기력의 일관성/변동성 신호
  2. **FTRateStd**: 자유투율 표준편차 — 자유투 획득 일관성
  3. **AstTORat**: 어시스트/턴오버 비율 — 공격 질적 지표
  4. **GapAvg**: `(NumWins * GapWins - NumLosses * GapLosses) / (NumWins + NumLosses)` — 압도 강도
- **Expected effect**: 평균 스탯이 놓치는 일관성·안정성 정보 추가 → effic 피처 보완
- **CV before**: Mean 0.17537
- **CV after**: —
- **Decision**: —

---

## 우선순위 10 — OT 스탯 정규화
> 구현 단순 (나누기 한 줄). 안 할 이유 없음. 보류에서 승격.

### [PENDING] OT(연장전) 스탯 정규화

- **Source**: `/Users/junlee789/Kaggle/march-mania-2026 (03.21)/Reference/2026/Code/2025 1st Place Solution (modeh7) — 2026 Adaptation.md`
- **Description**: 연장전이 있는 경기는 스탯이 부풀려지므로 `(40 + 5 * NumOT) / 40` 으로 나눠 정규화
- **Expected effect**: 연장전 경기의 스탯 왜곡 제거 → effic, box score 기반 피처 품질 향상
- **CV before**: Mean 0.17537
- **CV after**: —
- **Decision**: —

---

## 우선순위 11 — 상대팀 평균 스탯 (Opponent Stats)
> 수비력 간접 측정. 보류에서 승격.

### [PENDING] 상대팀 평균 스탯 (Opponent Stats) 피처 추가

- **Source**: `/Users/junlee789/Kaggle/march-mania-2026 (03.21)/Reference/2026/Code/2025 1st Place Solution (modeh7) — 2026 Adaptation.md`
- **Description**: 팀 자신의 평균 스탯뿐 아니라, 해당 팀을 상대한 팀들의 평균 스탯도 피처로 추가. 수비력을 간접 측정
- **Expected effect**: 공격력뿐 아니라 수비력 정보를 모델에 제공 → 예측력 향상
- **CV before**: Mean 0.17537
- **CV after**: —
- **Decision**: —

---

## 우선순위 12 — Interaction 피처
> 단순 추가. 비선형 복합 효과 포착. 보류에서 승격.

### [PENDING] Interaction 피처 추가 (SeedDiff × EloDiff, SeedDiff²)

- **Source**: `/Users/junlee789/Kaggle/march-mania-2026 (03.21)/Reference/2026/Code/🏀 March ML Mania 2026 | HistGB + XGB + CatBoost.md`
- **Description**: SeedDiff × EloDiff (시드차 × ELO차 곱), SeedDiff² (시드차 제곱) 인터랙션 피처 추가
- **Expected effect**: 시드 격차와 ELO 격차의 비선형 복합 효과를 모델이 학습
- **CV before**: Mean 0.17537
- **CV after**: —
- **Decision**: —

---

## 그룹 E — 실험적/리스크 전략 (마지막 검증)

---

## 우선순위 13 — Recency 가중치
> 불확실성 큼. 다른 것 다 끝난 뒤 마지막에 테스트. 단독 테스트.

### [PENDING] 시즌 Recency 가중치 (오래된 시즌 downweight)

- **Source**: `/Users/junlee789/Kaggle/march-mania-2026 (03.21)/Reference/2026/Code/Elo + Massey Ordinals + Four Factors Ensemble.md`
- **Description**: 훈련 데이터에서 오래된 시즌일수록 가중치를 줄임. `weight = decay^(max_season - season)`, 검증 최적값 `decay=0.55`
- **주의**: leave-one-year-out CV 구조와 상호작용이 불확실함. 개선 보장 없음
- **Expected effect**: 최근 시즌 패턴을 더 중시 → 최신 농구 트렌드 반영
- **CV before**: Mean 0.17537
- **CV after**: —
- **Decision**: —

---

## 우선순위 14 — Confidence Boosting (Isotonic 후 잔여 효과 검증용)
> Isotonic Calibration이 더 정교하게 동일한 역할 수행. Isotonic 적용 후에도 효과가 있는지 확인 용도로만 테스트.

### [PENDING] 예측값 신뢰도 강화 (Confidence Boosting)

- **Source**: `/Users/junlee789/Kaggle/march-mania-2026 (03.21)/Reference/2025/First Place Solution.md`
- **Description**: 모델 예측값이 0.85 미만인 경우 10% 상향 조정. `pred = pred + pred * 0.1 if pred < 0.85`. 2025년 1위가 사용한 후처리 전략
- **주의**: Isotonic Calibration(우선순위 8)이 데이터 기반으로 동일한 역할을 더 정교하게 수행함. 리스크 전략 — 맞으면 Brier 개선, 틀리면 악화
- **Expected effect**: 우유부단한 예측을 강하게 밀어붙임
- **CV before**: Mean 0.17537
- **CV after**: —
- **Decision**: —

---

## 보류 유지

### [HOLD] 리바운드 분리 + 3점슛 피처 재설계 (여성부 특화)

- **Source**: `/Users/junlee789/Kaggle/march-mania-2026 (03.21)/Reference/2026/discussion/Stop grouping your Rebounds! (And why "Live by the 3" is a trap in WNCAA).md`
- **Description**:
  1. 공격 리바운드(OR)와 수비 리바운드(DR) 분리 — DR이 승패 예측력 77.9%, OR은 50.9%(노이즈)
  2. 3점슛 수(FGM3) 대신 3점슛 성공률(3P%) 또는 eFG% 사용 — 토너먼트에서 예측력 57.7% → 51.7%로 급락
- **보류 이유**: effic 피처 내부 구조 수정 필요 → 시간 부족 시 제외
- **Decision**: —

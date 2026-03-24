# CONTEXT.md — March Machine Learning Mania 2026

컨텍스트 유지용 파일. 대회 구조, 규칙, 인사이트, 진행 상황 등을 기록.

---

## 대회 목표

- 대회: NCAA 대학 농구 토너먼트 경기 결과 확률 예측
- 메트릭: **Brier Score** (낮을수록 좋음)
- 제출 마감: **2026년 3월 19일 (목요일 오전)**
- 제출 형식: `ID=2026_TeamIdLow_TeamIdHigh`, `Pred=P(low beats high)`
- 남녀 토너먼트 통합 예측 (SampleSubmissionStage2.csv 기준)

---

## CV 전략 (Leave-One-Year-Out)

```
train 2003~2021 → val 2022
train 2003~2022 → val 2023
train 2003~2023 → val 2024
train 2003~2024 → val 2025
Mean CV Brier = 기준 지표
```

현재 CV 기준선 (전체 피처 ON, lgbm):
- Val 2022: 0.18726 | Val 2023: 0.21481 | Val 2024: 0.16554 | Val 2025: 0.13387
- **Mean CV Brier = 0.17537**

---

## 핵심 인사이트

- Massey Ordinals 전체 집계 (MeanRank_Diff)가 가장 강력한 피처
- GLM Quality (Bradley-Terry)는 약 30~60초 소요 — 마지막에 검토
- Massey Ordinals는 남성부 데이터만 존재 (여성부 매치업엔 0으로 채워짐)
- 2026 LB는 경기 종료 전까지 0.0 고정 → CV만이 유일한 기준

---

## 주요 피처 목록

| 피처 키 | 내용 |
|---------|------|
| seed | 시드 차이 |
| winrate | 정규시즌 승률 |
| elo | ELO 레이팅 |
| massey | Massey Ordinals (196개 시스템 → MeanRank/MedianRank) |
| effic | 공수 효율 |
| glm | GLM Quality (Bradley-Terry) |
| tourney | 역대 토너먼트 성적 |

---

## 대회 구조: Stage 1 vs Stage 2

### Stage 1 (이미 종료)
- 과거 데이터(2003~2025) 기반으로 모델을 검증하는 단계
- 과거 경기 결과로 리더보드 점수 산출 → 모델 능력 검증용
- Stage 2로 전환 시 Stage 1 제출물은 모두 무효화되고 리더보드 리셋됨

### Stage 2 (현재 진행 중)
- 2026 실제 토너먼트 경기를 예측하는 단계
- `SampleSubmissionStage2.csv` 기준으로 2026시즌 팀들의 모든 가능한 매치업 예측
- 실제 토너먼트에서 발생한 경기만 채점됨 (발생하지 않은 경기는 무시)
- Play-in 게임(화/수요일)은 채점 안 함

---

## 제출 규칙

- Stage 2에서 **여러 번 제출 가능**
- 마감 전에 **본인이 직접 하나를 "선택(select)"** 해야 최종 채점 대상이 됨
- 선택하지 않으면 시스템이 자동 선택 → 원하지 않는 파일이 뽑힐 수 있음
- **올해(2026)는 최종 선택 1개만 허용** (작년까지는 2개 가능했음)
- 마감: 토너먼트 첫 경기 시작 전 (목요일 오전, 2026-03-19)
- 마감 직전 제출 시 bandwidth 문제로 실패할 수 있으니 수요일 밤까지 완료 권장

---

## 데이터 업데이트 일정

- Selection Sunday(3/15) 당일 밤 또는 다음날 아침(3/16)에 최종 데이터 업데이트
  - NCAA 토너먼트 시드 포함
- Massey Ordinals는 DayNum=132 기준이지만, 일부 시스템은 월~수요일에 추가됨
  - 마감일까지 누적 업데이트 버전 별도 제공 예정

---

## 진행 상황

- 2026-03-17 기준: Stage 2 진행 중, **레퍼런스 리뷰 완료**
- 현재 CV 기준선: Mean CV Brier = **0.17537** (전체 피처 ON, lgbm)
  - Val 2022: 0.18726 | Val 2023: 0.21481 | Val 2024: 0.16554 | Val 2025: 0.13387
- 목표: 동메달권 (2025 기준 ~0.11257 이하)
- 제출 마감: **2026-03-20 (목) 오전**

### 데이터 현황 (2026-03-17 갱신 완료)

- **최신 데이터 적용 완료** — Selection Sunday(3/15) 이후 버전
- 2026 시드 데이터 포함 (MNCAATourneySeeds, WNCAATourneySeeds)
- Massey Ordinals: Day 133까지 존재
- 정규시즌: Day 118까지
- ※ Massey Ordinals는 마감 전까지 추가 업데이트될 수 있음 → 최종 제출 전 재다운로드 권장

### 레퍼런스 리뷰 결과 요약

읽은 레퍼런스: 2026 discussion 7개 + 2026 Code 6개 + 2025 Solutions 4개

**핵심 발견:**
1. **goto_conversion** — 매년 메달권 보장 검증된 방법론 (2025: 2위·3위, 2024: 3위). 베팅 배당률 기반 확률 변환. 반드시 구현 [MUST]
2. **PointDiff 회귀 → Spline 변환** — 2025 1위 핵심 기법. 분류 대신 점수차 회귀 후 Spline으로 확률 변환
3. **SOS + Rolling Form** — 상대팀 강도 + 최근 10경기 폼. 검증된 피처
4. **Isotonic Calibration** — 확률 과신뢰/과소신뢰 교정. Brier Score 직접 개선
5. **ELO 개선** — 홈코트 보정 + 승부차 로그 보정 + 시즌 간 평균회귀

### 전략 실행 순서 (Strategy-and-Idea.md 기준)

| 우선순위 | 그룹 | 전략 | 상태 |
|---------|------|------|------|
| 1 | A — 구조 변경 | goto_conversion [MUST] | PENDING |
| 2 | A — 구조 변경 | PointDiff → Spline 변환 | PENDING |
| 3 | B — 피처 품질 | ELO 개선 묶음 | PENDING |
| 4 | B — 피처 품질 | SOS + Rolling Form 묶음 | PENDING |
| 5 | B — 피처 품질 | 여성부 NET Rankings | PENDING |
| 6 | C — 확률 보정 | Isotonic Calibration | PENDING |
| 7 | D — 보조 피처 | Four Factors 품질 지표 묶음 | PENDING |
| 8 | D — 보조 피처 | OT 스탯 정규화 | PENDING |
| 9 | D — 보조 피처 | 상대팀 평균 스탯 (Opponent Stats) | PENDING |
| 10 | D — 보조 피처 | Interaction 피처 | PENDING |
| 11 | E — 리스크 | Recency 가중치 | PENDING |
| 12 | E — 리스크 | Confidence Boosting | PENDING |

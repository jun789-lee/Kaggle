# Calculate ELO-Ratings — lennarthaupts

- **원본**: https://www.kaggle.com/code/lennarthaupts/calculate-elo-ratings
- **추천수**: 281 | **작성일**: 2026-03-06
- **핵심 가치**: 깔끔한 ELO 구현체. 승부차 보정, 가중치, 요약 통계 모두 포함.

---

## 핵심 아이디어 요약

표준 ELO에 두 가지 확장을 추가:
1. **승부차 multiplier** — 대승일수록 ELO 변화 더 큼 (`(score_w - score_l) / alpha`)
2. **경기별 가중치** — 토너먼트 경기를 정규시즌과 다르게 처리 가능

출력은 팀-시즌 단위 요약 통계 7개:
- `Rating_Mean`, `Rating_Median`, `Rating_Last`, `Rating_Std`, `Rating_Max`, `Rating_Min`, `Rating_Trend`

---

## 구현 파라미터 (노트북 실제 사용값)

### 남성부
```python
initial_rating = width = 1200
k = 125
alpha = None          # 승부차 보정 OFF (단순 ELO)
tourney_weight = 0.75 # 토너먼트 경기 가중치 낮춤 (정규시즌 = 1.0)
```

### 여성부
```python
initial_rating = width = 1200
k = 190               # 여성부는 k 높게 설정
alpha = None
regular_weight = 0.95 # 정규시즌 가중치 약간 낮춤
tourney_weight = 1.0  # 토너먼트 경기 가중치 높음
```

---

## 핵심 코드 구조

### ELO 계산 함수

```python
def calculate_elo(teams, data, initial_rating=2000, k=140, width=None, alpha=None, weights=False):
    team_dict = {team: initial_rating for team in teams}
    if not width:
        width = initial_rating

    for wteam, lteam, ws, ls, w in zip(
        data.WTeamID, data.LTeamID, data.WScore, data.LScore, data.weight
    ):
        rateW = 1 / (1 + 10 ** ((team_dict[lteam] - team_dict[wteam]) / width))
        rateL = 1 - rateW

        margin_of_victory = (ws - ls) / alpha if alpha else 1

        team_dict[wteam] += w * k * margin_of_victory * (1 - rateW)
        team_dict[lteam] += w * k * margin_of_victory * (0 - rateL)
```

**우리 pipeline과의 차이점**:
- `alpha` 파라미터로 승부차 보정 ON/OFF 가능 (우리는 현재 OFF)
- `width`를 `initial_rating`과 동일하게 설정 (우리는 아마 400 사용)
- 경기별 `weight` 지원

### 요약 통계 생성

```python
results = grouped['Rating'].agg(['mean', 'median', 'std', 'min', 'max', 'last'])
results.columns = ['Rating_Mean', 'Rating_Median', 'Rating_Std', 'Rating_Min', 'Rating_Max', 'Rating_Last']
results['Rating_Trend'] = grouped.apply(
    lambda x: linregress(range(len(x)), x['Rating']).slope
)
```

**Rating_Trend**: 시즌 내 ELO 추세 (기울기) — 상승 중인 팀 vs 하락 중인 팀 구분

### 직접 제출 방식 (ELO만으로 제출)

```python
elo_dict = elo_df[elo_df.Season == 2026].set_index("TeamID")["Rating_Last"].to_dict()
submission.Pred = 1 / (1 + 10 ** ((T2_elo - T1_elo) / width))
```

---

## 우리 pipeline 대비 인사이트

| 항목 | lennarthaupts | 우리 pipeline |
|------|---------------|---------------|
| width | 1200 | ? (확인 필요) |
| k (남성) | 125 | ? |
| k (여성) | 190 | ? |
| 승부차 보정 | alpha=None (OFF) | OFF |
| 토너먼트 가중치 | 0.75 | 없음 |
| 시즌 간 평균회귀 | 없음 | 없음 |
| 홈코트 보정 | 없음 | 없음 |
| Rating_Trend 피처 | 있음 | 없음 |

### 우리가 추가할 수 있는 것

1. **Rating_Trend 피처**: `linregress`로 시즌 내 ELO 기울기 계산 → 상승세 팀 포착
2. **width=1200 실험**: 우리 width가 다를 경우 비교 테스트
3. **여성부 k=190**: 여성부 ELO 민감도 별도 튜닝
4. **토너먼트 경기 가중치 0.75**: 과거 토너먼트 결과를 학습에 활용 시 정규시즌보다 낮은 가중치

---

## 적용 우선순위

- `Rating_Trend` 피처: **우선순위 3 (ELO 개선 묶음)**에 포함 가능
- width/k 튜닝: ELO 개선 실험 시 함께 테스트
- 토너먼트 경기 가중치: pipeline에서 tourney 데이터를 학습에 포함할 때 고려
